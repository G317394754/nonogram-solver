// nonogram solver — make.fun nonogram-solver-01
//
// Scoring: an instance earns 1000 when the grid satisfies every row and column
// clue, else 0. Score = 1000 x the mean over the 10 instances.
//
// Two rules shape the design:
//  - The whole set shares one 60 s wall budget on 1 CPU.
//  - Every entry runs twice and both runs must write the same bytes, so the
//    budget is a deterministic work counter, never the clock.
//
// Line analysis: a clue b_0..b_{k-1} matches a line of n cells exactly when the
// line reads  '.'* b_0 '.'+ b_1 '.'+ ... '.'+ b_{k-1} '.'*  ('.' empty, '#' filled).
// That is a small DFA:
//   G_j         in a gap, the next block is j (G_0 before the first block, G_k after)
//   S_BEFORE(j) the separator before block j is owed
//   B(j,c)      block j has c cells filled, 1 <= c <= b_j
// The forward and backward reachable state sets give, for every cell, whether
// some legal placement fills it and whether some legal placement leaves it empty.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WORK = Number(process.env.MAKEFUN_WORK ?? 400000000);

let work = 0;
const spend = (n) => { work += n; return work > WORK; };

const UNK = 0, FILLED = 1, EMPTY = -1;

// 行分析：DFA 前后向可达（provably correct）
//
// 一个线索 b_0..b_{k-1} 在长度 n 的线上匹配一个 '#'/'.' 串。合法摆放恰好是：
//   '.'* b_0 '.'+ b_1 '.'+ ... '.'+ b_{k-1} '.'*
// （相邻块之间至少一个 '.'，首尾的 '.' 任意多个）。
//
// DFA 状态：
//   G_j (0<=j<=k)  「在空隙里，下一个块是 j」——G_0 在第一个块之前，G_k 在最后一块之后
//   B(j,c)        「块 j 已放了 c 格」(1<=c<=b_j)
// 转移（消费一个格子）：
//   G_j    --'.'--> G_j          （空隙可以再长）
//   G_j    --'#'--> B(j,1)       （j<k）
//   B(j,c) --'#'--> B(j,c+1)      （c<b_j：块还没放满，必须继续填）
//   B(j,b_j) --'.'--> G_{j+1}     （块放满，下一格必须是分隔空格）
//   G_k    --'.'--> G_k          （尾部空格任意多个）
//   G_k    无 '#' 转移
// 起始状态 G_0，接受状态 G_k。
//
// 前向可达 F[i] = 吃完前 i 格后可能处于的状态集合；
// 后向可达 B[i] = 从第 i 格开始还能走完的状态集合。
// 格 i 可以是 '#' ⟺ ∃ s∈F[i], s --'#'--> t 且 t∈B[i+1]；
// 格 i 可以是 '.' ⟺ ∃ s∈F[i], s --'.'--> t 且 t∈B[i+1]。
// 已定的格子（fixed）限制该格只能用某个值。

/** 该线索的 DFA。 */
function buildDfa(blocks) {
  const k = blocks.length;
  const G = (j) => j;                       // 0..k
  const base = k + 1;
  const B = (j, c) => base + blockOffset[j] + (c - 1);
  const blockOffset = [];
  let off = 0;
  for (let j = 0; j < k; j++) { blockOffset.push(off); off += blocks[j]; }
  const S = base + off;
  const fillNext = new Int32Array(S).fill(-1);
  const emptyNext = new Int32Array(S).fill(-1);
  for (let j = 0; j <= k; j++) {
    emptyNext[G(j)] = G(j);                 // 空隙自环
    if (j < k) fillNext[G(j)] = B(j, 1);    // 开始块 j
  }
  for (let j = 0; j < k; j++) {
    for (let c = 1; c <= blocks[j]; c++) {
      const s = B(j, c);
      if (c < blocks[j]) fillNext[s] = B(j, c + 1);
      else emptyNext[s] = G(j + 1);         // 块放满 → 必须一个分隔空格
    }
  }
  // Accept states: G_k (all blocks placed, trailing gap) AND B(k-1, b_{k-1})
  // (the last block ended exactly at the last cell — no trailing separator needed).
  const acceptMask = new Uint8Array(S);
  acceptMask[G(k)] = 1;
  if (k >= 1) acceptMask[B(k - 1, blocks[k - 1])] = 1;
  return { S, fillNext, emptyNext, start: G(0), acceptMask };
}

/** canFill / canEmpty；无解返回 null。 */
function analyzeLine(n, blocks, fixed) {
  const k = blocks.length;
  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  if (k === 0) {
    // 没有块 → 整行必须为空
    for (let i = 0; i < n; i++) { if (fixed[i] === FILLED) return null; canEmpty[i] = 1; }
    return { canFill, canEmpty };
  }
  const dfa = buildDfa(blocks);
  const { S, fillNext, emptyNext, start, acceptMask } = dfa;
  // 前向可达
  const F = new Array(n + 1);
  F[0] = new Uint8Array(S); F[0][start] = 1;
  for (let i = 0; i < n; i++) {
    const cur = F[i], nxt = new Uint8Array(S);
    const canF = fixed[i] !== EMPTY, canE = fixed[i] !== FILLED;
    for (let s = 0; s < S; s++) {
      if (!cur[s]) continue;
      if (canF) { const t = fillNext[s]; if (t >= 0) nxt[t] = 1; }
      if (canE) { const t = emptyNext[s]; if (t >= 0) nxt[t] = 1; }
    }
    F[i + 1] = nxt;
  }
  // 后向可达
  const Bw = new Array(n + 1);
  Bw[n] = new Uint8Array(S); Bw[n].set(acceptMask);
  for (let i = n - 1; i >= 0; i--) {
    const nxt = Bw[i + 1], cur = new Uint8Array(S);
    const canF = fixed[i] !== EMPTY, canE = fixed[i] !== FILLED;
    for (let s = 0; s < S; s++) {
      let ok = false;
      if (canF) { const t = fillNext[s]; if (t >= 0 && nxt[t]) ok = true; }
      if (!ok && canE) { const t = emptyNext[s]; if (t >= 0 && nxt[t]) ok = true; }
      if (ok) cur[s] = 1;
    }
    Bw[i] = cur;
  }
  for (let i = 0; i < n; i++) {
    const f = F[i], b = Bw[i + 1];
    for (let s = 0; s < S; s++) {
      if (!f[s]) continue;
      if (fixed[i] !== EMPTY) { const t = fillNext[s]; if (t >= 0 && b[t]) { canFill[i] = 1; break; } }
    }
    for (let s = 0; s < S; s++) {
      if (!f[s]) continue;
      if (fixed[i] !== FILLED) { const t = emptyNext[s]; if (t >= 0 && b[t]) { canEmpty[i] = 1; break; } }
    }
    if (!canFill[i] && !canEmpty[i]) return null;   // 该格无解
  }
  return { canFill, canEmpty };
}


/** 该线在固定格约束下的合法摆放数（DFA 前向路径计数，饱和到 cap）。 */
function countPlacements(n, blocks, fixed, cap = 1e15) {
  const k = blocks.length;
  if (k === 0) {
    for (let i = 0; i < n; i++) if (fixed[i] === FILLED) return 0;
    return 1;
  }
  const dfa = buildDfa(blocks);
  const { S, fillNext, emptyNext, start } = dfa;
  let cur = new Float64Array(S); cur[start] = 1;
  for (let i = 0; i < n; i++) {
    const nxt = new Float64Array(S);
    const cf = fixed[i] !== EMPTY, ce = fixed[i] !== FILLED;
    for (let s = 0; s < S; s++) {
      const v = cur[s];
      if (!v) continue;
      if (cf) { const t = fillNext[s]; if (t >= 0) nxt[t] += v; }
      if (ce) { const t = emptyNext[s]; if (t >= 0) nxt[t] += v; }
    }
    cur = nxt;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (dfa.acceptMask[s]) total += cur[s];
  return total > cap ? cap + 1 : total;
}

// ---------------------------------------------------------------- placements
/** 该线在 fixed 约束下的合法摆放（DFA 逐格生成）。 */
function placementsOf(n, blocks, fixed, cap) {
  const d = buildDfa(blocks);
  const { S, fillNext, emptyNext, start } = d;
  const out = [];
  const mask = new Uint8Array(n);
  const s0 = new Uint8Array(S);
  s0[start] = 1;
  const dfs = (i, live) => {
    if (out.length >= cap) return;
    if (i === n) { out.push(mask.slice()); return; }
    if (fixed[i] !== EMPTY) {
      const nxt = new Uint8Array(S);
      for (let s = 0; s < S; s++) if (live[s]) { const t = fillNext[s]; if (t >= 0) nxt[t] = 1; }
      let any = false;
      for (let s = 0; s < S; s++) if (nxt[s]) { any = true; break; }
      if (any) { mask[i] = 1; dfs(i + 1, nxt); mask[i] = 0; }
    }
    if (fixed[i] !== FILLED) {
      const nxt = new Uint8Array(S);
      for (let s = 0; s < S; s++) if (live[s]) { const t = emptyNext[s]; if (t >= 0) nxt[t] = 1; }
      let any = false;
      for (let s = 0; s < S; s++) if (nxt[s]) { any = true; break; }
      if (any) { mask[i] = 0; dfs(i + 1, nxt); }
    }
  };
  dfs(0, s0);
  return out;
}

// ---------------------------------------------------------------- solver
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

class Solver {
  constructor(p) {
    this.p = p;
    this.w = p.width; this.h = p.height;
    this.grid = new Int8Array(this.w * this.h);
    this.rowDirty = new Uint8Array(this.h).fill(1);
    this.colDirty = new Uint8Array(this.w).fill(1);
  }
  lineFixed(isRow, idx) {
    const n = isRow ? this.w : this.h;
    const f = new Int8Array(n);
    if (isRow) for (let i = 0; i < n; i++) f[i] = this.grid[idx * this.w + i];
    else for (let i = 0; i < n; i++) f[i] = this.grid[i * this.w + idx];
    return f;
  }
  setCell(pos, v) {
    if (this.grid[pos] !== UNK) return;
    this.grid[pos] = v;
    const y = (pos / this.w) | 0, x = pos % this.w;
    this.rowDirty[y] = 1; this.colDirty[x] = 1;
  }
  forceLine(isRow, idx) {
    const n = isRow ? this.w : this.h;
    const blocks = isRow ? this.p.rows[idx] : this.p.cols[idx];
    const r = analyzeLine(n, blocks, this.lineFixed(isRow, idx));
    if (!r) return false;
    for (let i = 0; i < n; i++) {
      const pos = isRow ? idx * this.w + i : i * this.w + idx;
      if (this.grid[pos] !== UNK) continue;
      if (r.canFill[i] && !r.canEmpty[i]) this.setCell(pos, FILLED);
      else if (!r.canFill[i] && r.canEmpty[i]) this.setCell(pos, EMPTY);
    }
    return true;
  }
  /** 0 = contradiction, 1 = settled, 2 = out of budget. */
  propagate() {
    for (;;) {
      let changed = false;
      for (let y = 0; y < this.h; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        if (spend(this.w * 6)) return 2;
        const b4 = this.grid.slice();
        if (!this.forceLine(true, y)) return 0;
        for (let i = 0; i < this.grid.length; i++) if (b4[i] !== this.grid[i]) { changed = true; break; }
      }
      for (let x = 0; x < this.w; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        if (spend(this.h * 6)) return 2;
        const b4 = this.grid.slice();
        if (!this.forceLine(false, x)) return 0;
        for (let i = 0; i < this.grid.length; i++) if (b4[i] !== this.grid[i]) { changed = true; break; }
      }
      if (!changed) return 1;
    }
  }
  markAll() { this.rowDirty.fill(1); this.colDirty.fill(1); }
  complete() {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNK) return false;
    return true;
  }
  verify() {
    const { w, h, grid } = this;
    const clueOf = (vals) => {
      const out = []; let run = 0;
      for (const v of vals) { if (v) run++; else if (run > 0) { out.push(run); run = 0; } }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < h; y++) {
      const v = []; for (let x = 0; x < w; x++) v.push(grid[y * w + x] === FILLED);
      if (!same(clueOf(v), this.p.rows[y])) return false;
    }
    for (let x = 0; x < w; x++) {
      const v = []; for (let y = 0; y < h; y++) v.push(grid[y * w + x] === FILLED);
      if (!same(clueOf(v), this.p.cols[x])) return false;
    }
    return true;
  }
  /** 最受限的歧义线：合法摆放数最少的。 */
  pickLine() {
    let best = null;
    for (let y = 0; y < this.h; y++) {
      const c = countPlacements(this.w, this.p.rows[y], this.lineFixed(true, y), 1e12);
      if (c <= 1) continue;
      if (!best || c < best.c) best = { isRow: true, idx: y, c };
    }
    for (let x = 0; x < this.w; x++) {
      const c = countPlacements(this.h, this.p.cols[x], this.lineFixed(false, x), 1e12);
      if (c <= 1) continue;
      if (!best || c < best.c) best = { isRow: false, idx: x, c };
    }
    return best;
  }
  /** 该线上的歧义格位置。 */
  ambiguousIn(isRow, idx) {
    const n = isRow ? this.w : this.h;
    const blocks = isRow ? this.p.rows[idx] : this.p.cols[idx];
    const fixed = this.lineFixed(isRow, idx);
    const r = analyzeLine(n, blocks, fixed);
    if (!r) return [];
    const out = [];
    for (let i = 0; i < n; i++) {
      if (fixed[i] !== UNK) continue;
      if (r.canFill[i] && r.canEmpty[i]) out.push(i);
    }
    return out;
  }
  /** 探测：某值导致矛盾 → 另一值必然成立（puzzle 保证有解）。 */
  probe() {
    for (let round = 0; round < 400; round++) {
      const L = this.pickLine();
      if (!L) return true;
      const cells = this.ambiguousIn(L.isRow, L.idx);
      if (!cells.length) return true;
      let forcedAny = false;
      for (const i of cells) {
        for (const v of [FILLED, EMPTY]) {
          if (spend(this.w * 8)) return false;
          const snap = this.grid.slice();
          const dirty = [this.rowDirty.slice(), this.colDirty.slice()];
          const pos = L.isRow ? L.idx * this.w + i : i * this.w + L.idx;
          this.setCell(pos, v);
          const st = this.propagate();
          if (st === 0) {
            this.grid.set(snap);
            this.rowDirty.set(dirty[0]); this.colDirty.set(dirty[1]);
            const other = v === FILLED ? EMPTY : FILLED;
            this.setCell(pos, other);
            if (this.propagate() !== 1) { this.grid.set(snap); this.rowDirty.set(dirty[0]); this.colDirty.set(dirty[1]); return false; }
            forcedAny = true;
            break;
          }
          this.grid.set(snap);
          this.rowDirty.set(dirty[0]); this.colDirty.set(dirty[1]);
          if (st === 2) return false;
        }
        if (forcedAny) break;
      }
      if (!forcedAny) return true;
    }
    return true;
  }
  search() {
    for (;;) {
      let st = this.propagate();
      if (st !== 1) return false;
      if (!this.probe()) return false;
      st = this.propagate();
      if (st !== 1) return false;
      if (this.complete()) return this.verify();
      const L = this.pickLine();
      if (!L) return false;
      const n = L.isRow ? this.w : this.h;
      const blocks = L.isRow ? this.p.rows[L.idx] : this.p.cols[L.idx];
      const fixed = this.lineFixed(L.isRow, L.idx);
      if (L.c <= 60) {
        const pls = placementsOf(n, blocks, fixed, 61);
        for (const m of pls) {
          if (spend(this.w * this.h)) return false;
          const snap = this.grid.slice();
          for (let i = 0; i < n; i++) {
            const pos = L.isRow ? L.idx * this.w + i : i * this.w + L.idx;
            this.grid[pos] = m[i] ? FILLED : EMPTY;
          }
          this.markAll();
          if (this.search()) return true;
          this.grid.set(snap);
          this.markAll();
        }
        return false;
      }
      const cells = this.ambiguousIn(L.isRow, L.idx);
      if (!cells.length) return false;
      const i = cells[0];
      for (const v of [FILLED, EMPTY]) {
        if (spend(this.w * this.h)) return false;
        const snap = this.grid.slice();
        const pos = L.isRow ? L.idx * this.w + i : i * this.w + L.idx;
        this.grid[pos] = v;
        this.markAll();
        if (this.search()) return true;
        this.grid.set(snap);
        this.markAll();
      }
      return false;
    }
  }
}

function render(grid, w, h) {
  const out = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += grid[y * w + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  mkdirSync(join(O, id), { recursive: true });
  let text;
  try {
    const s = new Solver(p);
    if (s.search() && s.verify()) text = render(s.grid, p.width, p.height);
    else { s.propagate(); text = render(s.grid, p.width, p.height); }
  } catch {
    text = Array.from({ length: p.height }, () => '.'.repeat(p.width)).join('\n') + '\n';
  }
  writeFileSync(join(O, id, 'solution.txt'), text);
}
