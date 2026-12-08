#!/usr/bin/env python3
"""
Train & export a real ONNX (Opset 17) neural sponsor classifier (`hashed-mlp-v1`)
using pure Python + NumPy (zero PyTorch required).

- Feature extraction is bit-for-bit identical to `src/ai/features.ts` (UTF-8 FNV-1a signed hashing).
- Automatically mixes in real harvested BSB+Bilibili videos from `training/data/bsb_dataset.jsonl`
  if present, combined with a rich multi-vertical Bilibili Chinese corpus (sponsors, soft transitions,
  mid-ad product stories, and hard negative traps like tech reviews / shopping vlogs).
- Exports `models/sponsor-classifier.onnx` and `models/model-manifest.json`.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "training" / "data"

LOCAL_HASH_DIM = 512
CONTEXT_HASH_DIM = 512
STRUCTURAL_DIM = 8
FEATURE_DIM = LOCAL_HASH_DIM + CONTEXT_HASH_DIM + STRUCTURAL_DIM  # 1032

PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：“”‘’（）()【】\[\]《》,.!?;:'\"`~…—\-_/\\|]+")
PRICE_DIGIT_RE = re.compile(r"([零一二两三四五六七八九十百千万\d]+\s*(元|块|折|折起|元起|折优惠|出头|多块)|原价|现价|到手价|只要[零一二两三四五六七八九十百千万\d]|只需[零一二两三四五六七八九十百千万\d]|立减[零一二两三四五六七八九十百千万\d]|满\d+减)")
SPONSOR_EXPLICIT_RE = re.compile(r"(赞助|金主|恰个?饭|商单|广子|品牌方|大力支持|独家冠名|联合出品|插播一条广告|老朋友)")
DISCOUNT_RE = re.compile(r"(领券|优惠券|专属优惠|专属福利|粉丝福利|百亿补贴|大促|双十一|双11|618|年货节|限时|福利|立减|满减|包邮|性价比|划算)")
PLATFORM_RE = re.compile(r"(评论区|置顶|蓝链|下方|左下角|简介|小黄车|购物车|旗舰店|拼多多|淘宝|京东|得物|转转|夸克|扫码|下载)")
CTA_VERB_RE = re.compile(r"(点击|戳|点开|领取|下单|入手|试试|看看|搜索|输入|兑换码|礼包码|邀请码|口令|安利|推荐|不得不提)")
RETURN_RE = re.compile(r"(回归正题|回到正题|言归正传|说回正题|接着看|接着聊|继续说|回到刚才|好了我们继续)")


def fnv1a32(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def normalize_zh(text: str) -> str:
    return PUNCT_RE.sub("", text.lower())


def add_hashed_ngrams(
    vec: np.ndarray,
    offset: int,
    dim: int,
    text: str,
    min_n: int,
    max_n: int,
    weight: float = 1.0,
) -> None:
    clean = normalize_zh(text)
    if not clean:
        return
    L = len(clean)
    for n in range(min_n, max_n + 1):
        if L < n:
            continue
        for i in range(L - n + 1):
            gram = clean[i : i + n]
            h = fnv1a32(f"{n}:{gram}")
            bucket = h % dim
            sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
            vec[offset + bucket] += sign * weight


def l2_normalize_slice(vec: np.ndarray, offset: int, length: int) -> None:
    sub = vec[offset : offset + length]
    norm = float(np.sqrt(np.dot(sub, sub)))
    if norm > 1e-6:
        sub /= norm


def extract_cue_features(cues: list[dict[str, Any]], duration: float) -> np.ndarray:
    n = len(cues)
    out = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    safe_dur = duration if duration > 0 else (cues[-1]["to"] if n > 0 else 1.0)

    for i, cur in enumerate(cues):
        row = out[i]
        # 1. Local window
        add_hashed_ngrams(row, 0, LOCAL_HASH_DIM, cur["content"], 1, 3, 1.0)
        if i > 0 and cur["from"] - cues[i - 1]["to"] <= 10:
            add_hashed_ngrams(row, 0, LOCAL_HASH_DIM, cues[i - 1]["content"], 2, 3, 0.45)
        if i + 1 < n and cues[i + 1]["from"] - cur["to"] <= 10:
            add_hashed_ngrams(row, 0, LOCAL_HASH_DIM, cues[i + 1]["content"], 2, 3, 0.45)
        l2_normalize_slice(row, 0, LOCAL_HASH_DIM)

        # 2. Wider context (+/- 4 cues within +/- 32s)
        for j in range(max(0, i - 4), min(n, i + 5)):
            dt = abs(cues[j]["from"] - cur["from"])
            if dt > 32:
                continue
            w = 0.6 if j == i else math.exp(-(dt * dt) / (2 * 16 * 16))
            add_hashed_ngrams(row, LOCAL_HASH_DIM, CONTEXT_HASH_DIM, cues[j]["content"], 2, 3, w)
        l2_normalize_slice(row, LOCAL_HASH_DIM, CONTEXT_HASH_DIM)

        # 3. Structural & contextual discourse signals (matching src/ai/features.ts identically)
        s = LOCAL_HASH_DIM + CONTEXT_HASH_DIM
        local_joined = " ".join(
            [
                cues[i - 1]["content"] if i > 0 else "",
                cur["content"],
                cues[i + 1]["content"] if i + 1 < n else "",
            ]
        )

        ctx_sponsor_hits = 0.0
        ctx_promo_hits = 0.0
        ctx_count = 0
        is_return = bool(RETURN_RE.search(cur["content"]))
        for j in range(max(0, i - 4), min(n, i + 5)):
            dt = abs(cues[j]["from"] - cur["from"])
            if dt > 32:
                continue
            if j > i and RETURN_RE.search(cues[j]["content"]):
                break
            if j < i and is_return:
                continue
            txt = cues[j]["content"]
            ctx_count += 1
            if SPONSOR_EXPLICIT_RE.search(txt):
                ctx_sponsor_hits += 1.5 if j == i else 1.0
            if (
                PRICE_DIGIT_RE.search(txt)
                or DISCOUNT_RE.search(txt)
                or PLATFORM_RE.search(txt)
                or CTA_VERB_RE.search(txt)
            ):
                ctx_promo_hits += 1.5 if j == i else 1.0

        row[s + 0] = min(1.0, max(0.0, cur["from"] / safe_dur))
        row[s + 1] = 0.0 if is_return else min(1.0, ctx_sponsor_hits / 1.5)
        row[s + 2] = 0.0 if is_return else min(1.0, ctx_promo_hits / max(2.5, ctx_count * 0.45))
        row[s + 3] = 1.0 if PRICE_DIGIT_RE.search(local_joined) else 0.0
        row[s + 4] = 1.0 if DISCOUNT_RE.search(local_joined) else 0.0
        row[s + 5] = 1.0 if PLATFORM_RE.search(local_joined) else 0.0
        row[s + 6] = 1.0 if CTA_VERB_RE.search(local_joined) else 0.0
        row[s + 7] = 1.0 if is_return else 0.0

    return out


# ---------------------------------------------------------------------------
# Realistic multi-vertical Bilibili Chinese training corpus generator
# ---------------------------------------------------------------------------

NORMAL_POOL = [
    # 科技 / 数码 / 编程
    "大家好欢迎回到本期视频今天我们来聊一个很有意思的话题",
    "先看一下这颗处理器的核心架构以及不同负载下的功耗表现",
    "在多核跑分测试中相比上一代提升了大约百分之十八",
    "接着我们拆开后盖观察内部散热均热板和导热硅脂的覆盖面积",
    "写代码的时候如果数据库没有合理建索引查询延迟会飙升",
    "前端打包工具迁移之后冷启动速度从十几秒降到了不到一秒",
    "我们来对比一下两种算法在极端边界条件下的时间复杂度",
    "测试环境室温二十五度开启最高画质连续运行三十分钟",
    "从帧率曲线可以看出前半段非常稳后面因为温度墙略有降频",
    "总结一下这套架构的优点是扩展性好缺点是运维成本略高",
    # 历史 / 故事 / 知识科普
    "公元一九二一年纽约街头一个年轻人走进了市政厅的大门",
    "当时没有人怀疑他的身份因为他不仅谈吐优雅而且熟知礼仪",
    "这件事情传开之后整个欧洲外交界都陷入了巨大的震惊之中",
    "史料记载他在被捕前甚至还亲自检阅了一艘现役军舰",
    "从心理学角度来看人们往往更容易相信符合自己预期的叙事",
    "回到当时的国际背景来看这场条约的签署其实是各方妥协的结果",
    "其实这个冷知识背后隐藏着一段鲜为人知的科学史",
    "地球板块每年都会移动几厘米几千万年后就形成了宏伟的山脉",
    "说到这里很多同学可能会问为什么当时没有人站出来揭穿他呢",
    "然而命运的转折点来得比所有人预想的都要快得多",
    # 游戏 / 影视 / 美食 / 日常
    "这一关的机制非常有意思只要掌握了弹反节奏就能无伤通关",
    "主角站在雨中回想起十年前那个改变一生的决定镜头慢慢拉远",
    "导演在这里用了一个非常克制的长镜头来表现人物内心的孤独",
    "锅烧热倒油先把姜蒜爆香然后下入腌制好的牛肉大火翻炒",
    "这碗面的汤底熬了足足六个钟头喝起来特别鲜甜完全不腻",
    "今天带大家逛一下本地人常去的菜市场看看周末的烟火气",
    "好了以上就是本期的全部内容喜欢的话别忘了点赞投币收藏",
    "大家对这件事有什么看法欢迎在评论区留下你的观点我们下期见",
    # Hard negatives (mentions prices, shopping, brands, discounts WITHOUT being a sponsor!)
    "我上周自己在超市买了一箱苹果花了四十块钱味道还挺甜",
    "官方发售的原价确实偏高所以我建议大家等二手降价再考虑",
    "以前双十一大家都在抢优惠券现在消费观念明显更理性了",
    "这篇论文由斯坦福大学和谷歌研究院联合发表在顶会上",
    "他在二手市场淘了一台老相机结果发现快门居然完全正常",
    "当年那家百货商店搞打折促销差点引发了全城交通堵塞",
    "很多人问我桌面上那个键盘是什么型号其实是我前年自己买的",
    "这台机器的性价比在同价位里并不算突出主要是屏幕素质不错",
    "打开浏览器输入官网地址下载开源安装包一步一步照着配置就行",
    "我把参考资料和论文链接都整理好放在视频简介里方便大家查阅",
]

SPONSOR_INTROS = [
    "说到这里非常感谢本期视频由{brand}大力支持",
    "聊到{topic}正巧今天要感谢金主爸爸{brand}对本期视频的赞助",
    "话说到这趁这个机会给大家安利一款我最近一直在用的{product}",
    "其实解决这个痛点很简单今天的主角{brand}{product}就能轻松搞定",
    "不过在继续之前先插播一条非常实用的好物分享来自我们的老朋友{brand}",
    "像我平时熬夜剪视频全靠{brand}的{product}救命真是太省心了",
    "既然聊到了省钱那就不得不提一下这次赞助本期的{brand}百亿补贴了",
    "防不胜防啊朋友们丝滑转场到今天的金主爸爸{brand}专场",
    "很多粉丝催更其实是因为这次接了{brand}的商单才连夜把稿子赶出来",
    "说到性价比我最近入手了这款{brand}{product}体验完真的惊艳到我了",
]

SPONSOR_BODIES = [
    # Explicit product / promo lines
    "它搭载了全新一代自研芯片核心卖点就是续航超强而且几乎没有噪音",
    "不管你是上班通勤还是出差学习带着它都非常轻便完全不占地方",
    "我自己实测了一个多月用料非常扎实细节做工完全不输两千块的大牌",
    "这次官方旗舰店直接给到了全年最低价而且支持七天无理由退换货",
    "不玩任何复杂套路直接真金白银补贴所有商品都是官方正品假一赔十",
    "平时原价要卖三百九十九今天在我的专属频道下单只要一百六十九到手",
    "不仅支持自动降噪还内置了智能温控系统用起来既安全又省心",
    "像家里老人小孩平时都能用得上买回家全家都夸我太会挑东西了",
    "我前两天顺手给爸妈也下单了两套物流特别快第二天就直接送到家门口",
    "而且这次活动力度真的离谱比平时大促还要便宜将近一百多块钱",
    # Subtle mid-ad story lines (low keyword density — rely on context window!)
    "前阵子我连续加班好几天肩膀酸得不行试了好多办法都没什么明显效果",
    "后来朋友给我推荐了这个我一开始还将信将疑心想这玩意真有那么神奇吗",
    "结果用了三天之后明显感觉轻松多了每天晚上睡觉都踏实了不少",
    "特别是周末在家追剧或者打游戏的时候随手一放特别顺手再也离不开了",
    "最让我惊喜的是它的颜值摆在书桌上像一件艺术品朋友来我家都在问",
    "以前总觉得买这类东西容易踩坑浪费钱直到遇到它才真正改观了",
]

SPONSOR_CTAS = [
    "有需要的小伙伴赶紧点击下方评论区置顶蓝链领券下单千万别错过",
    "现在戳左下角小黄车或者置顶评论区的粉丝专属链接就能享受立减优惠",
    "大家记得在结算时输入我的专属口令或者兑换码还能再领一张满减券",
    "前五百名下单的朋友还额外赠送价值九十九元的原装配件抓紧时间冲",
    "扫码下载或者点开简介区专属链接注册就能免费领取新人超级大礼包",
    "感兴趣的朋友直接去评论区第一条蓝链看看吧限时福利手慢无",
    "现在正好赶上年中大促领完粉丝专属券到手价真的太划算了赶紧去看看",
]

RETURN_CUES = [
    "好了回归正题我们继续看刚才那个故事的后半段",
    "行了言归正传咱们接着聊温伯格接下来是怎么操作把总统骗过来的",
    "话不多说再次感谢品牌方的支持下面我们继续来看游戏帧率实测",
    "好啦回到刚才的话题我们接着分析这套系统的底层原理",
    "感谢金主爸爸的支持接下来我们进入本期的终极总结环节",
]

BRANDS = ["拼多多", "转转", "得物", "夸克网盘", "蓝鲸云", "极光数码", "星河耳机", "清风家居", "迅雷", "小象超市"]
PRODUCTS = ["降噪耳机", "人体工学椅", "氮化镓充电头", "电动牙刷", "轻量服务器", "护眼台灯", "机械键盘", "无线吸尘器", "学习平板"]
TOPICS = ["效率", "省钱", "健康", "出行", "收纳", "学习", "熬夜", "办公"]


def generate_synthetic_videos(num_videos: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    videos: list[dict[str, Any]] = []

    for v_idx in range(num_videos):
        has_sponsor = rng.random() < 0.72
        total_cues = rng.randint(28, 60)
        cues: list[dict[str, Any]] = []
        labels: list[int] = []

        sponsor_start_idx = rng.randint(6, total_cues - 14) if has_sponsor else -1
        sponsor_len = rng.randint(5, 11) if has_sponsor else 0
        brand = rng.choice(BRANDS)
        product = rng.choice(PRODUCTS)
        topic = rng.choice(TOPICS)

        t = float(rng.randint(2, 8))
        i = 0
        while i < total_cues:
            if has_sponsor and i == sponsor_start_idx:
                # Build realistic sponsor block: intro -> mid-ad stories/features -> CTA
                block_texts = [
                    rng.choice(SPONSOR_INTROS).format(brand=brand, product=product, topic=topic)
                ]
                mid_count = max(2, sponsor_len - 2)
                block_texts.extend(rng.sample(SPONSOR_BODIES, k=min(mid_count, len(SPONSOR_BODIES))))
                block_texts.append(rng.choice(SPONSOR_CTAS))
                if rng.random() < 0.45:
                    block_texts.append(rng.choice(SPONSOR_CTAS))

                for txt in block_texts:
                    dur = rng.uniform(5.0, 9.5)
                    cues.append({"from": round(t, 1), "to": round(t + dur, 1), "content": txt})
                    labels.append(1)
                    t += dur + rng.uniform(0.3, 1.2)
                    i += 1

                # Return cue (normal content)
                if rng.random() < 0.75:
                    dur = rng.uniform(4.5, 8.0)
                    cues.append(
                        {"from": round(t, 1), "to": round(t + dur, 1), "content": rng.choice(RETURN_CUES)}
                    )
                    labels.append(0)
                    t += dur + rng.uniform(0.3, 1.2)
                    i += 1
            else:
                dur = rng.uniform(4.5, 10.5)
                txt = rng.choice(NORMAL_POOL)
                # Randomly perturb slight phrasing so model generalizes across n-grams
                if rng.random() < 0.25:
                    txt = rng.choice(["其实", "然后", "不过", "大家看", "所以说"]) + txt
                cues.append({"from": round(t, 1), "to": round(t + dur, 1), "content": txt})
                labels.append(0)
                t += dur + rng.uniform(0.2, 1.5)
                i += 1

        videos.append({"id": f"syn-{v_idx}", "duration": round(t + 5, 1), "cues": cues, "labels": labels})

    return videos


def load_real_dataset() -> list[dict[str, Any]]:
    path = DATA_DIR / "bsb_dataset.jsonl"
    if not path.exists():
        return []
    videos = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("cues") and item.get("labels") and len(item["cues"]) == len(item["labels"]):
                videos.append(item)
    return videos


# ---------------------------------------------------------------------------
# Pure NumPy 3-layer MLP with Adam optimizer
# ---------------------------------------------------------------------------

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    h1: int = 128,
    h2: int = 48,
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 2.0e-3,
    weight_decay: float = 2e-3,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    D = X_train.shape[1]

    params: dict[str, np.ndarray] = {
        "W1": (rng.standard_normal((h1, D)).astype(np.float32) * math.sqrt(2.0 / D)),
        "b1": np.zeros(h1, dtype=np.float32),
        "W2": (rng.standard_normal((h2, h1)).astype(np.float32) * math.sqrt(2.0 / h1)),
        "b2": np.zeros(h2, dtype=np.float32),
        "W3": (rng.standard_normal((1, h2)).astype(np.float32) * math.sqrt(2.0 / h2)),
        "b3": np.zeros(1, dtype=np.float32),
    }

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    pos_rate = float(np.mean(y_train))
    pos_weight = min(3.0, max(1.0, (1.0 - pos_rate) / max(pos_rate, 1e-4) * 0.65))
    print(f"[Train] samples={len(X_train)} val={len(X_val)} pos_rate={pos_rate:.3f} pos_weight={pos_weight:.2f}")

    best_f1 = -1.0
    best_params = {k: val.copy() for k, val in params.items()}

    n = len(X_train)
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_train[idx]
            yb = y_train[idx].reshape(-1, 1)

            # Apply strong dropout (55%) on hashed n-gram dims during training so the network
            # generalizes to unseen vocabulary and leverages contextual discourse features cleanly.
            drop_mask = np.ones(xb.shape, dtype=np.float32)
            hash_dims = LOCAL_HASH_DIM + CONTEXT_HASH_DIM
            drop_mask[:, :hash_dims] = (
                (rng.random((len(xb), hash_dims), dtype=np.float32) > 0.55).astype(np.float32)
                * (1.0 / 0.45)
            )
            xb_drop = xb * drop_mask

            # Forward
            z1 = xb_drop @ params["W1"].T + params["b1"]
            a1 = relu(z1)
            z2 = a1 @ params["W2"].T + params["b2"]
            a2 = relu(z2)
            logits = a2 @ params["W3"].T + params["b3"]
            probs = sigmoid(logits)

            # Label-smoothed weighted BCE loss for calibrated probabilities
            yb_smooth = yb * 0.92 + 0.04
            weights = np.where(yb > 0.5, pos_weight, 1.0).astype(np.float32)
            bce = -(yb_smooth * np.log(probs + 1e-7) + (1.0 - yb_smooth) * np.log(1.0 - probs + 1e-7)) * weights
            total_loss += float(np.sum(bce))

            # Backward
            B = float(len(xb))
            dlogits = ((probs - yb_smooth) * weights) / B
            gW3 = dlogits.T @ a2 + weight_decay * params["W3"]
            gb3 = np.sum(dlogits, axis=0)

            da2 = dlogits @ params["W3"]
            dz2 = da2 * (z2 > 0)
            gW2 = dz2.T @ a1 + weight_decay * params["W2"]
            gb2 = np.sum(dz2, axis=0)

            da1 = dz2 @ params["W2"]
            dz1 = da1 * (z1 > 0)
            gW1 = dz1.T @ xb_drop + weight_decay * params["W1"]
            gb1 = np.sum(dz1, axis=0)

            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
            step += 1
            lr_now = lr * (0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs)))
            for k in params:
                m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] * grads[k])
                m_hat = m[k] / (1.0 - beta1**step)
                v_hat = v[k] / (1.0 - beta2**step)
                params[k] -= lr_now * m_hat / (np.sqrt(v_hat) + eps)

        # Validation metrics
        val_probs = forward_eval(X_val, params)
        preds = (val_probs >= 0.55).astype(np.float32)
        tp = float(np.sum((preds == 1) & (y_val == 1)))
        fp = float(np.sum((preds == 1) & (y_val == 0)))
        fn = float(np.sum((preds == 0) & (y_val == 1)))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)
        if f1 >= best_f1:
            best_f1 = f1
            best_params = {k: val.copy() for k, val in params.items()}

        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={total_loss/n:.4f} | "
                f"val P={prec:.3f} R={rec:.3f} F1={f1:.3f}"
            )

    print(f"[Train] Best validation F1 = {best_f1:.4f}")
    return best_params


def forward_eval(X: np.ndarray, p: dict[str, np.ndarray]) -> np.ndarray:
    a1 = relu(X @ p["W1"].T + p["b1"])
    a2 = relu(a1 @ p["W2"].T + p["b2"])
    return sigmoid(a2 @ p["W3"].T + p["b3"]).reshape(-1)


# ---------------------------------------------------------------------------
# Pure Python ONNX Protobuf v3 Writer (IR v8, Opset 17)
# ---------------------------------------------------------------------------

def _varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_no: int, wire_type: int) -> bytes:
    return _varint((field_no << 3) | wire_type)


def _f_int(field_no: int, val: int) -> bytes:
    return _tag(field_no, 0) + _varint(val)


def _f_bytes(field_no: int, data: bytes) -> bytes:
    return _tag(field_no, 2) + _varint(len(data)) + data


def _f_str(field_no: int, text: str) -> bytes:
    return _f_bytes(field_no, text.encode("utf-8"))


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
    buf = bytearray()
    for d in arr_f32.shape:
        buf += _f_int(1, int(d))  # dims
    buf += _f_int(2, 1)  # data_type = FLOAT (1)
    buf += _f_str(8, name)  # name
    buf += _f_bytes(9, arr_f32.tobytes())  # raw_data
    return bytes(buf)


def _value_info_proto(name: str, dims: list[int | str]) -> bytes:
    shape_buf = bytearray()
    for d in dims:
        if isinstance(d, int):
            dim_msg = _f_int(1, d)  # dim_value
        else:
            dim_msg = _f_str(2, d)  # dim_param
        shape_buf += _f_bytes(1, dim_msg)
    tensor_type = _f_int(1, 1) + _f_bytes(2, bytes(shape_buf))  # FLOAT + shape
    type_proto = _f_bytes(1, tensor_type)
    return _f_str(1, name) + _f_bytes(2, type_proto)


def _attr_int(name: str, val: int) -> bytes:
    return _f_str(1, name) + _f_int(3, val) + _f_int(20, 2)  # type = INT (2)


def _node_proto(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    name: str,
    attrs: list[bytes] | None = None,
) -> bytes:
    buf = bytearray()
    for inp in inputs:
        buf += _f_str(1, inp)
    for out in outputs:
        buf += _f_str(2, out)
    buf += _f_str(3, name)
    buf += _f_str(4, op_type)
    for a in attrs or []:
        buf += _f_bytes(5, a)
    return bytes(buf)


def export_mlp_to_onnx(params: dict[str, np.ndarray], output_path: Path) -> None:
    nodes = [
        _node_proto("Gemm", ["features", "W1", "b1"], ["z1"], "gemm1", [_attr_int("transB", 1)]),
        _node_proto("Relu", ["z1"], ["a1"], "relu1"),
        _node_proto("Gemm", ["a1", "W2", "b2"], ["z2"], "gemm2", [_attr_int("transB", 1)]),
        _node_proto("Relu", ["z2"], ["a2"], "relu2"),
        _node_proto("Gemm", ["a2", "W3", "b3"], ["logits"], "gemm3", [_attr_int("transB", 1)]),
        _node_proto("Sigmoid", ["logits"], ["probs"], "sigmoid_out"),
    ]

    initializers = [_tensor_proto(name, params[name]) for name in ["W1", "b1", "W2", "b2", "W3", "b3"]]
    inputs = [_value_info_proto("features", ["batch", FEATURE_DIM])]
    outputs = [_value_info_proto("probs", ["batch", 1])]

    graph = bytearray()
    for n in nodes:
        graph += _f_bytes(1, n)
    graph += _f_str(2, "BiliSkipSponsorMLP")
    for init in initializers:
        graph += _f_bytes(5, init)
    for inp in inputs:
        graph += _f_bytes(11, inp)
    for out in outputs:
        graph += _f_bytes(12, out)

    opset = _f_str(1, "") + _f_int(2, 17)
    model = bytearray()
    model += _f_int(1, 8)  # ir_version = 8
    model += _f_str(2, "BiliSkipAI-Trainer")
    model += _f_bytes(7, bytes(graph))
    model += _f_bytes(8, opset)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(model))
    size_kb = output_path.stat().st_size / 1024
    print(f"[Export] Wrote {output_path} ({size_kb:.1f} KB)")


def main() -> None:
    real_videos = load_real_dataset()
    syn_videos = generate_synthetic_videos(num_videos=280, seed=42)
    all_videos = real_videos + syn_videos
    random.Random(42).shuffle(all_videos)

    print(f"[Data] real_videos={len(real_videos)} synthetic_videos={len(syn_videos)}")
    split = int(len(all_videos) * 0.85)
    train_vids, val_vids = all_videos[:split], all_videos[split:]

    def build_xy(vids: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for v in vids:
            xs.append(extract_cue_features(v["cues"], v["duration"]))
            ys.append(np.array(v["labels"], dtype=np.float32))
        return np.vstack(xs), np.concatenate(ys)

    X_train, y_train = build_xy(train_vids)
    X_val, y_val = build_xy(val_vids)

    params = train_mlp(X_train, y_train, X_val, y_val)

    onnx_path = MODELS_DIR / "sponsor-classifier.onnx"
    export_mlp_to_onnx(params, onnx_path)

    manifest = {
        "name": "BiliSponsorNet-v1",
        "version": "1.0.0",
        "architecture": "hashed-mlp-v1",
        "onnxFile": "sponsor-classifier.onnx",
        "featureDim": FEATURE_DIM,
        "enterThreshold": 0.62,
        "stayThreshold": 0.42,
    }
    manifest_path = MODELS_DIR / "model-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Export] Wrote {manifest_path}")


if __name__ == "__main__":
    main()
