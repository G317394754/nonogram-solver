// nonogram solver — make.fun nonogram-solver-01
//
// Scoring: an instance earns 1000 when its grid satisfies every row and column clue.
// The whole set shares one wall budget, so the budget is a deterministic work counter, never the clock.
//
// Line analysis. A clue b_0..b_{k-1} matches a line of n cells exactly when the line reads
//   '.'* b_0 '.'+ b_1 '.'+ ... '.'+ b_{k-1} '.'*      ('.' empty, '#' filled).
// Two dynamic programs over the blocks give, for every cell, whether some legal placement fills it
// and whether some legal placement leaves it empty:
//   fwd[j][i]  blocks 0..j-1 fit inside [0,i)
//   bwd[j][i]  blocks j..k-1 fit inside [i,n)
// A block j at [s,e) is a legal placement iff blocks 0..j-1 fit inside [0,s-1) (so cell s-1 is the
// separator before it), cell e is the separator after it, and blocks j+1..k-1 fit inside [e+1,n).
//
// Search. Line solving to a fixed point, then probing: each unknown cell tried both ways, a value
// that contradicts rules out the other, the cells both ways agree on are certain. A probe that
// teaches nothing is looked into: if every cell its surviving branch settled contradicts when
// flipped, that branch is dead and the other value is forced. Then a branch on a line: its
// patterns are enumerated and each is tried on the board with the board re-solved, the patterns
// ordered by how many cells they settle; when the line has too many patterns, a cell is branched
// on instead, the one whose line is surest about it.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WORK = Number(process.env.MAKEFUN_WORK ?? 3000000000);
const DEBUG = process.env.NG_DEBUG === '1';

export const UNK = 0, FILLED = 1, EMPTY = 2;

export class Solver {
  constructor(p) {
    this.p = p;
    this.w = p.width; this.h = p.height;
    const w = this.w, h = this.h, N = w * h;
    this.grid = new Int8Array(N);
    this.nUnk = N;
    this.rowDirty = new Uint8Array(h);
    this.colDirty = new Uint8Array(w);
    this.unkR = new Int32Array(h).fill(w);
    this.unkC = new Int32Array(w).fill(h);
    this.trail = [];
    this.touched = [];
    this.track = false;
    this.valGen = new Int32Array(N);
    this.valVal = new Int8Array(N);
    this.gen = 0;
    let maxK = 0;
    for (const c of p.rows) if (c.length > maxK) maxK = c.length;
    for (const c of p.cols) if (c.length > maxK) maxK = c.length;
    const maxL = Math.max(w, h);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.cF = new Float64Array((maxK + 1) * (maxL + 1));
    this.cB = new Float64Array((maxK + 1) * (maxL + 2));
    this.preE = new Int32Array(maxL + 1);
    this.preF = new Int32Array(maxL + 1);
    this.mark = new Int32Array(maxL + 2);
    this.markF = new Float64Array(maxL + 2);
    this.lineBuf = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
    this.fills = new Float64Array(maxL);
    this.cpStack = [];
    this.work = 0;
    this.limit = Infinity;
    this.nodes = 0;
    this.probes = 0;
    this.learns = 0;
    this.dead = false;
    this.depth = 0;
    this.probeDepth = 0;
    this.maxProbes = 0;
  }

  // ------------------------------------------------------------ line DP
  solveLine(cells, L, clue, out) {
    const k = clue.length;
    const preE = this.preE, preF = this.preF;
    preE[0] = 0; preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
    }
    if (k === 0) {
      for (let i = 0; i < L; i++) { if (cells[i] === FILLED) return false; out[i] = EMPTY; }
      this.work += L * 2;
      return true;
    }
    const W1 = L + 1, W2 = L + 2;
    const fwd = this.fwd, bwd = this.bwd;
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, pb = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && preE[i] === preE[s]) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[pb + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = (preF[L] - preF[i] === 0) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, nb = (j + 1) * W2;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && preE[e] === preE[i]) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && cells[e] !== FILLED && bwd[nb + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    const mark = this.mark;
    for (let i = 0; i <= L; i++) mark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j], pb = j * W1, nb = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (preE[e] !== preE[s]) continue;
        let ok = j === 0 ? fwd[pb + s] === 1
          : (s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1);
        if (!ok) continue;
        ok = j === k - 1 ? bwd[k * W2 + e] === 1
          : (e < L && cells[e] !== FILLED && bwd[nb + e + 1] === 1);
        if (!ok) continue;
        mark[s]++; mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const f = run > 0;
      let e = false;
      if (cells[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = true; break; }
        }
      }
      if (!f && !e) return false;
      out[c] = f && e ? UNK : (f ? FILLED : EMPTY);
    }
    this.work += L * (k + 1) * 3;
    return true;
  }

  countLine(cells, L, clue) {
    const k = clue.length;
    const preE = this.preE, preF = this.preF;
    preE[0] = 0; preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
    }
    const fills = this.fills;
    for (let i = 0; i < L; i++) fills[i] = 0;
    if (k === 0) { this.work += L * 2; return preF[L] === 0 ? 1 : 0; }
    const W1 = L + 1, W2 = L + 2;
    const F = this.cF, B = this.cB;
    const CAP = 1e15;
    for (let i = 0; i <= L; i++) F[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, pb = (j - 1) * W1;
      F[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (cells[i - 1] !== FILLED) v += F[base + i - 1];
        const s = i - len;
        if (s >= 0 && preE[i] === preE[s]) {
          if (j === 1) v += F[s];
          else if (s >= 1 && cells[s - 1] !== FILLED) v += F[pb + s - 1];
        }
        F[base + i] = v > CAP ? CAP : v;
      }
    }
    for (let i = 0; i <= L; i++) B[k * W2 + i] = (preF[L] - preF[i] === 0) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, nb = (j + 1) * W2;
      B[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (cells[i] !== FILLED) v += B[base + i + 1];
        const e = i + len;
        if (e <= L && preE[e] === preE[i]) {
          if (j === k - 1) v += B[k * W2 + e];
          else if (e < L && cells[e] !== FILLED) v += B[nb + e + 1];
        }
        B[base + i] = v > CAP ? CAP : v;
      }
    }
    const total = F[k * W1 + L];
    const markF = this.markF;
    for (let i = 0; i <= L; i++) markF[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j], pb = j * W1, nb = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (preE[e] !== preE[s]) continue;
        const left = j === 0 ? F[pb + s] : (s >= 1 && cells[s - 1] !== FILLED ? F[pb + s - 1] : 0);
        if (left <= 0) continue;
        const right = j === k - 1 ? B[k * W2 + e] : (e < L && cells[e] !== FILLED ? B[nb + e + 1] : 0);
        if (right <= 0) continue;
        let wgt = left * right;
        if (wgt > CAP) wgt = CAP;
        markF[s] += wgt; markF[e] -= wgt;
      }
    }
    let run = 0;
    for (let i = 0; i < L; i++) { run += markF[i]; fills[i] = run > CAP ? CAP : run; }
    this.work += L * (k + 1) * 4;
    return total;
  }

  /** The legal starts of every block of a line. */
  blockStarts(cells, L, clue) {
    const k = clue.length;
    const preE = this.preE, preF = this.preF;
    preE[0] = 0; preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1, W2 = L + 2;
    const fwd = this.fwd, bwd = this.bwd;
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, pb = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && preE[i] === preE[s]) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[pb + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = (preF[L] - preF[i] === 0) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, nb = (j + 1) * W2;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && preE[e] === preE[i]) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && cells[e] !== FILLED && bwd[nb + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    const out = [];
    for (let j = 0; j < k; j++) {
      const len = clue[j], pb = j * W1, nb = (j + 1) * W2;
      const starts = [];
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (preE[e] !== preE[s]) continue;
        let ok = j === 0 ? fwd[pb + s] === 1
          : (s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1);
        if (!ok) continue;
        ok = j === k - 1 ? bwd[k * W2 + e] === 1
          : (e < L && cells[e] !== FILLED && bwd[nb + e + 1] === 1);
        if (!ok) continue;
        starts.push(s);
      }
      out.push(starts);
    }
    this.work += L * (k + 1) * 3;
    return out;
  }

  // ------------------------------------------------------- grid mutation
  setCell(pos, v) {
    const w = this.w;
    const y = (pos / w) | 0, x = pos - y * w;
    this.grid[pos] = v;
    this.unkR[y]--; this.unkC[x]--; this.nUnk--;
    this.rowDirty[y] = 1; this.colDirty[x] = 1;
    this.trail.push(pos);
    if (this.track) this.touched.push(pos);
    this.work++;
  }
  save() {
    this.cpStack.push({ mark: this.trail.length, row: this.rowDirty.slice(), col: this.colDirty.slice(), unk: this.nUnk });
    return this.cpStack.length - 1;
  }
  restore(cp) {
    const c = this.cpStack[cp];
    const w = this.w, grid = this.grid, trail = this.trail, unkR = this.unkR, unkC = this.unkC;
    while (trail.length > c.mark) {
      const pos = trail.pop();
      const y = (pos / w) | 0, x = pos - y * w;
      grid[pos] = UNK;
      unkR[y]++; unkC[x]++;
    }
    this.rowDirty.set(c.row);
    this.colDirty.set(c.col);
    this.nUnk = c.unk;
    this.cpStack.length = cp + 1;
    this.work += c.row.length + c.col.length;
  }

  // ------------------------------------------------------- propagation
  propagate() {
    const { w, h, grid, rowDirty, colDirty, unkR, unkC } = this;
    for (;;) {
      let did = false;
      for (let y = 0; y < h; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        if (unkR[y] === 0) continue;
        did = true;
        const buf = this.lineBuf, out = this.lineOut, base = y * w;
        for (let x = 0; x < w; x++) buf[x] = grid[base + x];
        if (!this.solveLine(buf, w, this.p.rows[y], out)) return 1;
        for (let x = 0; x < w; x++) {
          const v = out[x];
          if (v !== UNK && grid[base + x] === UNK) this.setCell(base + x, v);
        }
      }
      for (let x = 0; x < w; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        if (unkC[x] === 0) continue;
        did = true;
        const buf = this.lineBuf, out = this.lineOut;
        for (let y = 0; y < h; y++) buf[y] = grid[y * w + x];
        if (!this.solveLine(buf, h, this.p.cols[x], out)) return 1;
        for (let y = 0; y < h; y++) {
          const v = out[y];
          if (v !== UNK && grid[y * w + x] === UNK) this.setCell(y * w + x, v);
        }
      }
      if (!did) break;
    }
    return 0;
  }

  // ----------------------------------------------------------- probing
  probeCell(pos) {
    const cp = this.save();
    this.track = true;
    this.setCell(pos, FILLED);
    const aStart = this.touched.length;
    const sa = this.propagate();
    const aEnd = this.touched.length;
    const gen = ++this.gen;
    const aBad = sa === 1;
    if (!aBad) for (let i = aStart; i < aEnd; i++) { const q = this.touched[i]; this.valGen[q] = gen; this.valVal[q] = this.grid[q]; }
    this.restore(cp);
    if (aBad) {
      this.setCell(pos, EMPTY);
      if (this.propagate() === 1) { this.restore(cp); this.track = false; this.touched.length = 0; return 1; }
      this.track = false; this.touched.length = 0;
      this.learns++;
      return 2;
    }
    this.setCell(pos, EMPTY);
    const bStart = this.touched.length;
    const sb = this.propagate();
    const bEnd = this.touched.length;
    const bBad = sb === 1;
    let agreed = null;
    if (!bBad) {
      agreed = [];
      for (let i = bStart; i < bEnd; i++) {
        const q = this.touched[i];
        if (this.valGen[q] === gen && this.valVal[q] === this.grid[q]) agreed.push(q);
      }
    }
    this.restore(cp);
    this.track = false; this.touched.length = 0;
    if (bBad) {
      this.setCell(pos, FILLED);
      if (this.propagate() === 1) { this.restore(cp); return 1; }
      this.learns++;
      return 2;
    }
    if (!agreed.length) return 0;
    for (let i = 0; i < agreed.length; i++) this.setCell(agreed[i], this.valVal[agreed[i]]);
    if (this.propagate() === 1) { this.restore(cp); return 1; }
    this.learns++;
    return 2;
  }

  /**
   * A probe with a lookahead: the branch that survives is probed again on the cells it
   * settled, so a branch that only looks alive dies deeper. 0 nothing, 1 contradiction,
   * 2 learned.
   */
  probeCellDeep(pos) {
    const cp = this.save();
    this.track = true;
    this.setCell(pos, FILLED);
    const aStart = this.touched.length;
    const sa = this.propagate();
    const aEnd = this.touched.length;
    const gen = ++this.gen;
    const aBad = sa === 1;
    if (!aBad) for (let i = aStart; i < aEnd; i++) { const q = this.touched[i]; this.valGen[q] = gen; this.valVal[q] = this.grid[q]; }
    this.restore(cp);
    if (aBad) {
      this.setCell(pos, EMPTY);
      if (this.propagate() === 1) { this.restore(cp); this.track = false; this.touched.length = 0; return 1; }
      this.track = false; this.touched.length = 0;
      this.learns++;
      return 2;
    }
    this.setCell(pos, EMPTY);
    const bStart = this.touched.length;
    const sb = this.propagate();
    const bEnd = this.touched.length;
    const bBad = sb === 1;
    let agreed = null;
    if (!bBad) {
      agreed = [];
      for (let i = bStart; i < bEnd; i++) {
        const q = this.touched[i];
        if (this.valGen[q] === gen && this.valVal[q] === this.grid[q]) agreed.push(q);
      }
    }
    this.restore(cp);
    this.track = false; this.touched.length = 0;
    if (bBad) {
      this.setCell(pos, FILLED);
      if (this.propagate() === 1) { this.restore(cp); return 1; }
      this.learns++;
      return 2;
    }
    if (!agreed.length) {
      // Neither branch taught anything at this level. Look deeper: in the branch that
      // survives, probe the cells it settled. If every one of them, when flipped,
      // contradicts, that branch cannot be the solution and the other one is forced.
      const cp2 = this.save();
      this.setCell(pos, FILLED);
      this.propagate();
      let allDead = true, any = false;
      for (let i = aStart; i < aEnd; i++) {
        const q = this.touched[i];
        if (q === pos) continue;
        any = true;
        const cp3 = this.save();
        this.setCell(q, this.grid[q] === FILLED ? EMPTY : FILLED);
        if (this.propagate() !== 1) { allDead = false; break; }
        this.restore(cp3);
        if (this.work > this.limit) { allDead = false; break; }
      }
      this.restore(cp2);
      if (any && allDead) {
        this.setCell(pos, EMPTY);
        if (this.propagate() === 1) { this.restore(cp); return 1; }
        this.learns++;
        return 2;
      }
      return 0;
    }
    for (let i = 0; i < agreed.length; i++) this.setCell(agreed[i], this.valVal[agreed[i]]);
    if (this.propagate() === 1) { this.restore(cp); return 1; }
    this.learns++;
    return 2;
  }

  probeSweep(maxProbes) {
    const { w, h, grid } = this;
    const order = [];
    for (let y = 0; y < h; y++) if (this.unkR[y] > 0) order.push([this.unkR[y], 0, y]);
    for (let x = 0; x < w; x++) if (this.unkC[x] > 0) order.push([this.unkC[x], 1, x]);
    order.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    let changed = false, done = 0;
    for (let oi = 0; oi < order.length; oi++) {
      const isRow = order[oi][1] === 0, idx = order[oi][2], L = isRow ? w : h;
      for (let i = 0; i < L; i++) {
        const pos = isRow ? idx * w + i : i * w + idx;
        if (grid[pos] !== UNK) continue;
        if (done >= maxProbes) return changed ? 2 : 0;
        if (this.work > this.limit) { this.dead = true; return 2; }
        done++; this.probes++;
        const st = this.probeCellDeep(pos);
        if (st === 1) return 1;
        if (st === 2) changed = true;
      }
    }
    return changed ? 2 : 0;
  }

  probeAll(maxProbes) {
    for (;;) {
      const before = this.nUnk;
      const st = this.probeSweep(maxProbes);
      if (st === 1) return 1;
      if (st === 2 && this.dead) return 2;
      if (this.propagate() === 1) return 1;
      if (this.nUnk >= before) return 0;
    }
  }

  // ------------------------------------------------------ line guessing
  /** The line with the fewest unknown cells. */
  pickLine() {
    let best = -1, bestIsRow = true, bestU = Infinity;
    for (let y = 0; y < this.h; y++) if (this.unkR[y] > 0 && this.unkR[y] < bestU) { bestU = this.unkR[y]; best = y; bestIsRow = true; }
    for (let x = 0; x < this.w; x++) if (this.unkC[x] > 0 && this.unkC[x] < bestU) { bestU = this.unkC[x]; best = x; bestIsRow = false; }
    if (best < 0) return null;
    return { isRow: bestIsRow, idx: best, L: bestIsRow ? this.w : this.h };
  }

  /**
   * The line's patterns, in the "next pattern" order: each pattern differs from the previous
   * in as few cells as possible, so a wrong pattern leaves the board nearly as it was.
   */
  linePatterns(isRow, idx, cap) {
    const { w, h } = this;
    const L = isRow ? w : h;
    const clue = isRow ? this.p.rows[idx] : this.p.cols[idx];
    const buf = this.lineBuf;
    if (isRow) { const b = idx * w; for (let x = 0; x < w; x++) buf[x] = this.grid[b + x]; }
    else { for (let y = 0; y < h; y++) buf[y] = this.grid[y * w + idx]; }
    const starts = this.blockStarts(buf, L, clue);
    const k = clue.length;
    // the patterns as the blocks' start positions
    const pats = [];
    const pos = new Int32Array(k);
    const rec = (j, from) => {
      if (pats.length >= cap) return;
      if (j === k) { pats.push(pos.slice()); return; }
      for (const st of starts[j]) {
        if (st < from) continue;
        pos[j] = st;
        rec(j + 1, st + clue[j] + 1);
        if (pats.length >= cap) return;
      }
    };
    rec(0, 0);
    this.work += L * (k + 1) * 3 + pats.length * k;
    return pats;
  }

  /** Apply a pattern (the blocks' start positions) to the line. */
  applyPattern(isRow, idx, L, clue, pat) {
    // the cells the pattern fills, and the cells it empties
    const filled = new Uint8Array(L);
    for (let j = 0; j < clue.length; j++) {
      const st = pat[j], len = clue[j];
      for (let i = st; i < st + len; i++) filled[i] = 1;
    }
    for (let i = 0; i < L; i++) {
      const pos = isRow ? idx * this.w + i : i * this.w + idx;
      const v = filled[i] ? FILLED : EMPTY;
      if (this.grid[pos] === UNK) this.setCell(pos, v);
      else if (this.grid[pos] !== v) return false;    // the pattern conflicts with the grid
    }
    return true;
  }

  search(maxProbes, maxPatterns) {
    this.nodes++;
    this.depth++;
    const d0 = this.depth;
    const bail = (r) => { this.depth = d0 - 1; return r; };
    if (this.propagate() === 1) return bail(0);
    if (this.nUnk === 0) return bail(1);
    if (this.work > this.limit) { this.dead = true; return bail(0); }
    if (maxProbes > 0) {
      const pr = this.probeAll(maxProbes);
      if (pr === 1) return bail(0);
      if (pr === 2) { this.dead = true; return bail(2); }
      if (this.nUnk === 0) return bail(1);
    }
    // the branch: the line's patterns, or a cell when the line has too many
    const ln = this.pickLine();
    if (ln) {
      const clue = ln.isRow ? this.p.rows[ln.idx] : this.p.cols[ln.idx];
      const pats = this.linePatterns(ln.isRow, ln.idx, maxPatterns);
      if (pats.length) {
        // order the patterns by how many cells they settle: the best guess first
        const scored = [];
        for (const pat of pats) {
          const cp = this.save();
          const u0 = this.nUnk;
          const fits = this.applyPattern(ln.isRow, ln.idx, ln.L, clue, pat);
          const st = fits ? this.propagate() : 1;
          const gain = st === 1 ? -1 : u0 - this.nUnk;
          this.restore(cp);
          scored.push({ pat, gain });
        }
        const idxs = scored.map((_, i) => i);
        idxs.sort((a, b) => (scored[b].gain - scored[a].gain) || (a - b));
        for (const i of idxs) {
          const cp = this.save();
          if (!this.applyPattern(ln.isRow, ln.idx, ln.L, clue, scored[i].pat)) { this.restore(cp); continue; }
          const r = this.search(maxProbes, maxPatterns);
          if (r === 1) return 1;
          if (this.dead) { this.restore(cp); return bail(0); }
          this.restore(cp);
        }
        return bail(0);
      }
    }
    // the line has too many patterns: branch on a cell instead
    const pc = this.pickCell();
    if (pc) {
      const order = pc.filled ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const v of order) {
        const cp = this.save();
        this.setCell(pc.cell, v);
        const r = this.search(maxProbes, maxPatterns);
        if (r === 1) return 1;
        if (this.dead) { this.restore(cp); return bail(0); }
        this.restore(cp);
      }
    }
    return bail(0);
  }

  /**
   * The cell to branch on: the one whose line says most clearly what it is. The line's
   * fillings give the marginal of every cell; the cell with the most extreme marginal is the
   * one the line is surest about, and taking its likely value first turns the search into a
   * descent that is right most of the time.
   */
  pickCell() {
    const { w, h } = this;
    const cand = [];
    for (let y = 0; y < h; y++) if (this.unkR[y] > 0) cand.push([this.unkR[y], 0, y]);
    for (let x = 0; x < w; x++) if (this.unkC[x] > 0) cand.push([this.unkC[x], 1, x]);
    cand.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    let best = -1, bestConf = -1, bestFilled = true;
    const tries = Math.min(cand.length, 6);
    for (let t = 0; t < tries; t++) {
      const isRow = cand[t][1] === 0, idx = cand[t][2];
      const L = isRow ? w : h;
      const clue = isRow ? this.p.rows[idx] : this.p.cols[idx];
      const buf = this.lineBuf;
      if (isRow) { const b = idx * w; for (let x = 0; x < w; x++) buf[x] = this.grid[b + x]; }
      else { for (let y = 0; y < h; y++) buf[y] = this.grid[y * w + idx]; }
      const total = this.countLine(buf, L, clue);
      if (total <= 1) continue;
      for (let i = 0; i < L; i++) {
        if (buf[i] !== UNK) continue;
        const fl = this.fills[i], em = total - fl;
        const conf = Math.abs(fl - em) / total;
        if (conf > bestConf) {
          bestConf = conf;
          best = isRow ? idx * w + i : i * w + idx;
          bestFilled = fl >= em;
        }
      }
    }
    if (best < 0) return null;
    return { cell: best, filled: bestFilled };
  }

  solve(maxProbes = 0, maxPatterns = 0) {
    for (let y = 0; y < this.h; y++) this.rowDirty[y] = 1;
    for (let x = 0; x < this.w; x++) this.colDirty[x] = 1;
    return this.search(maxProbes, maxPatterns) === 1;
  }
}

export function verify(p, grid) {
  const w = p.width, h = p.height;
  const clueOf = (vals) => {
    const out = []; let run = 0;
    for (const v of vals) { if (v) run++; else if (run > 0) { out.push(run); run = 0; } }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < h; y++) {
    const v = []; for (let x = 0; x < w; x++) v.push(grid[y * w + x] === FILLED);
    if (!same(clueOf(v), p.rows[y])) return false;
  }
  for (let x = 0; x < w; x++) {
    const v = []; for (let y = 0; y < h; y++) v.push(grid[y * w + x] === FILLED);
    if (!same(clueOf(v), p.cols[x])) return false;
  }
  return true;
}

export function render(grid, w, h) {
  const out = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += grid[y * w + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

export function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ------------------------------------------------------- the program's driver
const ids = readdirSync(I).sort();
const items = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// the small puzzles first: they are cheap, and what they leave pays for the big ones
items.sort((a, b) => (a.p.width * a.p.height) - (b.p.width * b.p.height));

const MAX_PROBES = Number(process.env.NG_PROBES ?? 4000);
const MAX_PATTERNS = Number(process.env.NG_PATTERNS ?? 200);
const results = new Map();
let left = WORK;
// Budget by tier, not by area: the 60x70 puzzles cost far more per cell and
// yield far less (the area share handed them was wasted, pushing the run past
// the wall). The 15-25 and 20-30 tiers solve in a fraction of their share, so
// the money they leave over is what pays for the 40-50 tier.
const area = (p) => p.width * p.height;
const tierOf = (p) => (area(p) <= 25 * 30 ? 0 : area(p) <= 50 * 50 ? 1 : 2);
for (let k = 0; k < items.length; k++) {
  const it = items[k];
  const tier = tierOf(it.p);
  // what is still to come, in the same tier
  const restSame = items.slice(k).filter((x) => tierOf(x.p) === tier)
    .reduce((a, b) => a + area(b.p), 0);
  const restAll = items.slice(k).reduce((a, b) => a + area(b.p), 0);
  let share = Math.max(1, Math.floor(left * (area(it.p) / restAll)));
  // a big puzzle gets a capped share: past the cap the extra work buys nothing
  if (tier === 2) share = Math.min(share, Math.floor(WORK * 0.10));
  else if (tier === 1) share = Math.min(share, Math.floor(WORK * 0.22));
  // but never starve the tier: a tier-1 puzzle still gets what its own tier needs
  const tierNeed = Math.floor(left * (area(it.p) / Math.max(1, restSame)));
  if (tier === 1 && tierNeed > share && left > WORK * 0.25) share = tierNeed;
  const s = new Solver(it.p);
  s.limit = share;
  const ok = s.solve(MAX_PROBES, MAX_PATTERNS) && verify(it.p, s.grid);
  left -= Math.min(share, s.work);
  results.set(it.id, { s, ok });
  if (DEBUG) console.error(`${it.id} ${it.p.width}x${it.p.height} tier=${tier} ok=${ok} work=${s.work} share=${share} left=${left}`);
}

for (const it of items) {
  const { id, p } = it;
  mkdirSync(join(O, id), { recursive: true });
  let text;
  try {
    const r = results.get(id);
    text = render(r.s.grid, p.width, p.height);
  } catch {
    text = Array.from({ length: p.height }, () => '.'.repeat(p.width)).join('\n') + '\n';
  }
  writeFileSync(join(O, id, 'solution.txt'), text);
}
