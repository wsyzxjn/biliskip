/**
 * Zero-dependency browser tokenizers supporting:
 *   1. WordPiece (`vocab.txt`) for `chinese-electra-small`, `minirbt-h256`, `bge-small-zh`
 *   2. HuggingFace `tokenizer.json` (Unigram / BPE / WordPiece) for `mmBERT-small` (Gemma2) & `Chinese-ModernBERT`
 */

export interface EncodedSequence {
  inputIds: BigInt64Array;
  attentionMask: BigInt64Array;
  tokenTypeIds: BigInt64Array;
  seqLen: number;
}

export interface LongVideoEncoded {
  inputIds: BigInt64Array;
  attentionMask: BigInt64Array;
  seqLen: number;
  /** Token index range [startTok, endTok) belonging to each subtitle cue */
  cueSpans: Array<{ cueIndex: number; startTok: number; endTok: number }>;
}

export interface BrowserTokenizer {
  encodeText(text: string): number[];
  encodeBatch(texts: string[], maxLength?: number, dynamicPad?: boolean): EncodedSequence;
  encodeLongVideoCues(
    cues: Array<{ content: string }>,
    maxLength?: number,
  ): LongVideoEncoded;
}

function isCjkChar(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0xf900 && cp <= 0xfaff)
  );
}

function isPunctuation(ch: string): boolean {
  const cp = ch.codePointAt(0) ?? 0;
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return /[，。！？、；：“”‘’（）【】《》…—]/.test(ch);
}

abstract class BaseTokenizer implements BrowserTokenizer {
  protected abstract clsId: number;
  protected abstract sepId: number;
  protected abstract padId: number;

  abstract encodeText(text: string): number[];

  encodeBatch(texts: string[], maxLength = 128, dynamicPad = false): EncodedSequence {
    const batchSize = texts.length;
    const tokenLists: number[][] = new Array(batchSize);
    let actualMax = 2;

    for (let b = 0; b < batchSize; b++) {
      const body = this.encodeText(texts[b]).slice(0, Math.max(0, maxLength - 2));
      const tokens = [this.clsId, ...body, this.sepId];
      tokenLists[b] = tokens;
      if (tokens.length > actualMax) actualMax = tokens.length;
    }

    const seqLen = dynamicPad ? Math.min(maxLength, actualMax) : maxLength;
    const inputIds = new BigInt64Array(batchSize * seqLen);
    const attentionMask = new BigInt64Array(batchSize * seqLen);
    const tokenTypeIds = new BigInt64Array(batchSize * seqLen);

    for (let b = 0; b < batchSize; b++) {
      const offset = b * seqLen;
      const tokens = tokenLists[b];
      for (let i = 0; i < seqLen; i++) {
        if (i < tokens.length) {
          inputIds[offset + i] = BigInt(tokens[i]);
          attentionMask[offset + i] = 1n;
        } else {
          inputIds[offset + i] = BigInt(this.padId);
          attentionMask[offset + i] = 0n;
        }
        tokenTypeIds[offset + i] = 0n;
      }
    }

    return { inputIds, attentionMask, tokenTypeIds, seqLen };
  }

  encodeLongVideoCues(
    cues: Array<{ content: string }>,
    maxLength = 4096,
  ): LongVideoEncoded {
    const tokens: number[] = [this.clsId];
    const cueSpans: Array<{ cueIndex: number; startTok: number; endTok: number }> = [];

    for (let idx = 0; idx < cues.length; idx++) {
      const pieceIds = this.encodeText(cues[idx].content);
      if (pieceIds.length === 0) continue;
      // Reserve 1 slot for final [SEP] and 1 slot for inter-cue separator
      if (tokens.length + pieceIds.length + 1 >= maxLength) {
        const remaining = maxLength - 1 - tokens.length;
        if (remaining <= 0) break;
        const startTok = tokens.length;
        for (let k = 0; k < remaining; k++) tokens.push(pieceIds[k]);
        cueSpans.push({ cueIndex: idx, startTok, endTok: tokens.length });
        break;
      }
      const startTok = tokens.length;
      for (const id of pieceIds) tokens.push(id);
      const endTok = tokens.length;
      cueSpans.push({ cueIndex: idx, startTok, endTok });
      if (tokens.length + 1 < maxLength) {
        tokens.push(this.sepId);
      }
    }

    if (tokens[tokens.length - 1] !== this.sepId && tokens.length < maxLength) {
      tokens.push(this.sepId);
    }

    const seqLen = tokens.length;
    const inputIds = new BigInt64Array(seqLen);
    const attentionMask = new BigInt64Array(seqLen);
    for (let i = 0; i < seqLen; i++) {
      inputIds[i] = BigInt(tokens[i]);
      attentionMask[i] = 1n;
    }

    return { inputIds, attentionMask, seqLen, cueSpans };
  }
}

export class WordPieceTokenizer extends BaseTokenizer {
  private vocab = new Map<string, number>();
  protected clsId: number;
  protected sepId: number;
  protected padId: number;
  private unkId: number;

  constructor(vocabText: string) {
    super();
    const lines = vocabText.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const token = lines[i];
      if (token.length > 0) {
        this.vocab.set(token, i);
      }
    }
    this.clsId = this.vocab.get('[CLS]') ?? 101;
    this.sepId = this.vocab.get('[SEP]') ?? 102;
    this.unkId = this.vocab.get('[UNK]') ?? 100;
    this.padId = this.vocab.get('[PAD]') ?? 0;
  }

  private basicTokenize(text: string): string[] {
    const spaced: string[] = [];
    for (const ch of text.toLowerCase()) {
      const cp = ch.codePointAt(0) ?? 0;
      if (isCjkChar(cp) || isPunctuation(ch)) {
        spaced.push(' ', ch, ' ');
      } else {
        spaced.push(ch);
      }
    }
    return spaced
      .join('')
      .trim()
      .split(/\s+/)
      .filter((t) => t.length > 0);
  }

  private wordPieceTokenize(token: string): number[] {
    const exact = this.vocab.get(token);
    if (exact !== undefined) return [exact];

    const chars = Array.from(token);
    if (chars.length > 100) return [this.unkId];

    const ids: number[] = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let matchedId: number | undefined;
      while (start < end) {
        const sub = (start > 0 ? '##' : '') + chars.slice(start, end).join('');
        const id = this.vocab.get(sub);
        if (id !== undefined) {
          matchedId = id;
          break;
        }
        end--;
      }
      if (matchedId === undefined) return [this.unkId];
      ids.push(matchedId);
      start = end;
    }
    return ids;
  }

  encodeText(text: string): number[] {
    const ids: number[] = [];
    for (const word of this.basicTokenize(text)) {
      ids.push(...this.wordPieceTokenize(word));
    }
    return ids;
  }
}

interface HfTokenizerJson {
  added_tokens?: Array<{ id: number; content: string; special?: boolean }>;
  model?: {
    type?: 'BPE' | 'Unigram' | 'WordPiece';
    unk_id?: number;
    unk_token?: string;
    vocab?: Record<string, number> | Array<[string, number]>;
    merges?: Array<string | [string, string]>;
  };
}

/**
 * Pure-TypeScript loader for HuggingFace `tokenizer.json` (supports Unigram SentencePiece,
 * BPE, and WordPiece — compatible with `mmBERT-small` Gemma2 tokenizer and `Chinese-ModernBERT`).
 */
export class HfJsonTokenizer extends BaseTokenizer {
  private modelType: 'BPE' | 'Unigram' | 'WordPiece';
  private vocabMap = new Map<string, number>();
  private unigramScores = new Map<string, number>();
  private bpeRanks = new Map<string, number>();
  private maxPieceLen = 16;

  protected clsId: number;
  protected sepId: number;
  protected padId: number;
  private unkId: number;

  constructor(jsonText: string) {
    super();
    const parsed = JSON.parse(jsonText) as HfTokenizerJson;
    const model = parsed.model ?? {};

    if (Array.isArray(model.vocab)) {
      this.modelType = model.type ?? 'Unigram';
      for (let i = 0; i < model.vocab.length; i++) {
        const [piece, score] = model.vocab[i];
        this.vocabMap.set(piece, i);
        this.unigramScores.set(piece, score);
        const len = Array.from(piece).length;
        if (len > this.maxPieceLen && len <= 32) this.maxPieceLen = len;
      }
    } else {
      this.modelType = model.type ?? (model.merges ? 'BPE' : 'WordPiece');
      const obj = model.vocab ?? {};
      for (const [piece, id] of Object.entries(obj)) {
        this.vocabMap.set(piece, id);
      }
    }

    if (Array.isArray(model.merges)) {
      for (let i = 0; i < model.merges.length; i++) {
        const m = model.merges[i];
        const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
        this.bpeRanks.set(key, i);
      }
    }

    for (const tok of parsed.added_tokens ?? []) {
      this.vocabMap.set(tok.content, tok.id);
    }

    this.clsId =
      this.vocabMap.get('<bos>') ??
      this.vocabMap.get('[CLS]') ??
      this.vocabMap.get('<s>') ??
      2;
    this.sepId =
      this.vocabMap.get('<eos>') ??
      this.vocabMap.get('[SEP]') ??
      this.vocabMap.get('</s>') ??
      1;
    this.padId =
      this.vocabMap.get('<pad>') ??
      this.vocabMap.get('[PAD]') ??
      0;
    this.unkId =
      model.unk_id ??
      this.vocabMap.get(model.unk_token ?? '<unk>') ??
      this.vocabMap.get('[UNK]') ??
      3;
  }

  private encodeUnigram(text: string): number[] {
    const normalized = '\u2581' + text.trim().replace(/\s+/g, '\u2581');
    const chars = Array.from(normalized);
    const n = chars.length;
    if (n === 0) return [];

    const bestScore = new Float64Array(n + 1).fill(-Infinity);
    const prevIdx = new Int32Array(n + 1).fill(-1);
    const chosenId = new Int32Array(n + 1).fill(this.unkId);
    bestScore[0] = 0;

    for (let i = 0; i < n; i++) {
      if (bestScore[i] === -Infinity) continue;
      const limit = Math.min(n, i + this.maxPieceLen);
      let matched = false;
      let piece = '';
      for (let j = i; j < limit; j++) {
        piece += chars[j];
        const id = this.vocabMap.get(piece);
        if (id !== undefined) {
          matched = true;
          const sc = bestScore[i] + (this.unigramScores.get(piece) ?? -10);
          if (sc > bestScore[j + 1]) {
            bestScore[j + 1] = sc;
            prevIdx[j + 1] = i;
            chosenId[j + 1] = id;
          }
        }
      }
      if (!matched) {
        const sc = bestScore[i] - 20;
        if (sc > bestScore[i + 1]) {
          bestScore[i + 1] = sc;
          prevIdx[i + 1] = i;
          chosenId[i + 1] = this.unkId;
        }
      }
    }

    const out: number[] = [];
    let cur = n;
    while (cur > 0 && prevIdx[cur] >= 0) {
      out.push(chosenId[cur]);
      cur = prevIdx[cur];
    }
    out.reverse();
    return out;
  }

  private encodeBpe(text: string): number[] {
    // Support both SentencePiece-style (\u2581 with leading prefix space, e.g. Gemma2 / mmBERT)
    // and standard space-split BPE.
    const usesSpSpace = this.vocabMap.has('\u2581');
    const trimmed = text.trim();
    if (!trimmed) return [];
    const prepared = usesSpSpace ? '\u2581' + trimmed.replace(/\s+/g, '\u2581') : trimmed;
    const parts = usesSpSpace ? [prepared] : prepared.split(/\s+/).filter(Boolean);
    const ids: number[] = [];

    for (const part of parts) {
      let symbols = Array.from(part);
      while (symbols.length > 1) {
        let bestRank = Infinity;
        let bestPos = -1;
        for (let i = 0; i < symbols.length - 1; i++) {
          const rank = this.bpeRanks.get(`${symbols[i]} ${symbols[i + 1]}`);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestPos = i;
          }
        }
        if (bestPos < 0) break;
        symbols = [
          ...symbols.slice(0, bestPos),
          symbols[bestPos] + symbols[bestPos + 1],
          ...symbols.slice(bestPos + 2),
        ];
      }
      for (const sym of symbols) {
        const direct = this.vocabMap.get(sym);
        if (direct !== undefined) {
          ids.push(direct);
        } else {
          // UTF-8 byte fallback (<0xXX>) used by Gemma2 / mmBERT tokenizers for rare emojis/chars
          const bytes = new TextEncoder().encode(sym);
          let fallbackOk = false;
          for (const b of bytes) {
            const hexTok = `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`;
            const bid = this.vocabMap.get(hexTok);
            if (bid !== undefined) {
              ids.push(bid);
              fallbackOk = true;
            }
          }
          if (!fallbackOk) ids.push(this.unkId);
        }
      }
    }
    return ids;
  }

  encodeText(text: string): number[] {
    if (!text.trim()) return [];
    if (this.modelType === 'Unigram') return this.encodeUnigram(text);
    if (this.modelType === 'BPE') return this.encodeBpe(text);
    // Fallback WordPiece inside tokenizer.json
    const ids: number[] = [];
    for (const ch of Array.from(text.toLowerCase())) {
      if (/\s/.test(ch)) continue;
      ids.push(this.vocabMap.get(ch) ?? this.unkId);
    }
    return ids;
  }
}
