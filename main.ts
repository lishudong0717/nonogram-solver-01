// Nonogram solver — original code written for make.fun nonogram-solver-01.
// Strategy: exact line solving by prefix/suffix DP (all placements of a line
// consistent with the known cells, intersected), constraint propagation to a
// fixed point, then deterministic depth-first search branching on the line
// with the fewest placements (falling back to a single-cell branch when a
// line has too many placements to enumerate). All work budgets are by
// deterministic node counts, never by the wall clock, so two runs are
// byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Scratch buffers reused by lineForced / countPlacements (single-threaded,
// calls are strictly sequential, so reuse is safe). Max line length 70,
// max blocks 25.
const SCRATCH_W = 26;
const prefBuf = new Uint8Array(71 * SCRATCH_W);
const suffBuf = new Uint8Array(71 * SCRATCH_W);
const countBuf = new Float64Array(71 * SCRATCH_W);

// ---------- line DP ----------
// known: Int8Array length n, -1 unknown, 0 empty, 1 filled.
// clue: block lengths.
// Returns null when no placement fits, otherwise an Int8Array of forced
// values (-1 unknown, 0 must be empty, 1 must be filled).
function lineForced(known: Int8Array, clue: number[]): Int8Array | null {
  const n = known.length;
  const k = clue.length;
  const W = k + 1;
  // pref[i*W+j]: first j blocks fit in the first i cells.
  const pref = prefBuf;
  pref.fill(0, 0, (n + 1) * W);
  pref[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!pref[i * W + j]) continue;
      // cell i empty
      if (known[i] !== 1) pref[(i + 1) * W + j] = 1;
      // block j starts at i
      if (j < k) {
        const L = clue[j]!;
        if (i + L <= n) {
          let ok = true;
          for (let t = 0; t < L; t++) if (known[i + t] === 0) { ok = false; break; }
          if (ok) {
            if (j === k - 1) {
              pref[(i + L) * W + (j + 1)] = 1;
            } else if (i + L < n && known[i + L] !== 1) {
              pref[(i + L + 1) * W + (j + 1)] = 1;
            }
          }
        }
      }
    }
  }
  if (!pref[n * W + k]) return null;
  // suff[i*W+j]: blocks j..k-1 fit in cells i..n-1.
  const suff = suffBuf;
  suff.fill(0, 0, (n + 1) * W);
  suff[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (known[i] !== 1 && suff[(i + 1) * W + j]) v = 1;
      if (!v && j < k) {
        const L = clue[j]!;
        if (i + L <= n) {
          let ok = true;
          for (let t = 0; t < L; t++) if (known[i + t] === 0) { ok = false; break; }
          if (ok) {
            if (j === k - 1) {
              if (suff[(i + L) * W + (j + 1)]) v = 1;
            } else if (i + L < n && known[i + L] !== 1) {
              if (suff[(i + L + 1) * W + (j + 1)]) v = 1;
            }
          }
        }
      }
      suff[i * W + j] = v;
    }
  }
  const out = new Int8Array(n);
  for (let p = 0; p < n; p++) {
    let canEmpty = false;
    let canFill = false;
    // Case A: p is a free empty cell (before the first block, between
    // blocks after their mandatory gap, or after the last block).
    if (known[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (pref[p * W + j] && suff[(p + 1) * W + j]) { canEmpty = true; break; }
      }
    }
    // Case B: p is the mandatory gap cell right after block j-1.
    if (!canEmpty && known[p] !== 1) {
      for (let j = 1; j <= k; j++) {
        const L = clue[j - 1]!;
        const s = p - L;
        if (s < 0) continue;
        let ok = true;
        for (let u = 0; u < L; u++) if (known[s + u] === 0) { ok = false; break; }
        if (!ok) continue;
        if (pref[s * W + (j - 1)] && suff[(p + 1) * W + j]) { canEmpty = true; break; }
      }
    }
    if (known[p] !== 0) {
      outer: for (let j = 0; j < k; j++) {
        const L = clue[j]!;
        for (let t = 0; t < L; t++) {
          const s = p - t;
          if (s < 0 || s + L > n) continue;
          let ok = true;
          for (let u = 0; u < L; u++) if (known[s + u] === 0) { ok = false; break; }
          if (!ok) continue;
          const gap = j === k - 1 ? 0 : 1;
          if (s + L + gap > n) continue;
          if (gap === 1 && known[s + L] === 1) continue;
          if (pref[s * W + j] && suff[(s + L + gap) * W + (j + 1)]) { canFill = true; break outer; }
        }
      }
    }
    if (!canEmpty && !canFill) return null;
    out[p] = canFill && !canEmpty ? 1 : !canFill && canEmpty ? 0 : -1;
  }
  return out;
}

// Number of placements of a line consistent with known, capped at cap+1.
function countPlacements(known: Int8Array, clue: number[], cap: number): number {
  const n = known.length;
  const k = clue.length;
  const W = k + 1;
  const dp = countBuf;
  dp.fill(0, 0, (n + 1) * W);
  dp[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const c = dp[i * W + j];
      if (!c) continue;
      if (known[i] !== 1) dp[(i + 1) * W + j] = Math.min(cap + 1, dp[(i + 1) * W + j] + c);
      if (j < k) {
        const L = clue[j]!;
        if (i + L <= n) {
          let ok = true;
          for (let t = 0; t < L; t++) if (known[i + t] === 0) { ok = false; break; }
          if (ok) {
            if (j === k - 1) dp[(i + L) * W + (j + 1)] = Math.min(cap + 1, dp[(i + L) * W + (j + 1)] + c);
            else if (i + L < n && known[i + L] !== 1) dp[(i + L + 1) * W + (j + 1)] = Math.min(cap + 1, dp[(i + L + 1) * W + (j + 1)] + c);
          }
        }
      }
    }
  }
  return dp[n * W + k];
}

// Enumerate all placements (as Int8Array of 0/1) consistent with known, up to limit.
function enumeratePlacements(known: Int8Array, clue: number[], limit: number): Int8Array[] {
  const n = known.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n); // 0 empty, 1 filled (defaults 0)
  const rec = (pos: number, j: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      // remaining cells must not be known-filled
      for (let p = pos; p < n; p++) if (known[p] === 1) return;
      out.push(cur.slice());
      return;
    }
    const L = clue[j]!;
    // start s from pos to n - (sum of remaining blocks + gaps)
    let rem = 0;
    for (let t = j; t < k; t++) rem += clue[t]!;
    rem += k - j - 1;
    for (let s = pos; s + rem <= n; s++) {
      // cells pos..s-1 must not be known-filled
      let ok = true;
      for (let p = pos; p < s; p++) if (known[p] === 1) { ok = false; break; }
      if (!ok) break; // moving s further only adds more forced-empty cells
      for (let t = 0; t < L; t++) if (known[s + t] === 0) { ok = false; break; }
      if (!ok) continue;
      if (j < k - 1) {
        if (s + L >= n || known[s + L] === 1) continue;
      }
      for (let t = 0; t < L; t++) cur[s + t] = 1;
      rec(s + L + (j < k - 1 ? 1 : 0), j + 1);
      for (let t = 0; t < L; t++) cur[s + t] = 0;
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------- puzzle ----------
class Puzzle {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array; // -1 unknown, 0 empty, 1 filled, row-major
  nodes = 0;
  nodeBudget: number;
  exhausted = false;

  constructor(W: number, H: number, rows: number[][], cols: number[][]) {
    this.W = W; this.H = H; this.rows = rows; this.cols = cols;
    this.grid = new Int8Array(W * H).fill(-1);
    const cells = W * H;
    this.nodeBudget = cells <= 800 ? 30000 : cells <= 2200 ? 2000 : 500;
  }

  rowLine(r: number): Int8Array { return this.grid.subarray(r * this.W, (r + 1) * this.W); }
  colLine(c: number): Int8Array {
    const a = new Int8Array(this.H);
    for (let r = 0; r < this.H; r++) a[r] = this.grid[r * this.W + c]!;
    return a;
  }
  setCol(c: number, a: Int8Array): void {
    for (let r = 0; r < this.H; r++) this.grid[r * this.W + c] = a[r]!;
  }

  // Propagate line-forced cells to a fixed point, work-queue style:
  // only lines intersecting a changed cell are reprocessed.
  // False on contradiction. seeds (optional) are the line indices to
  // start from (0..H-1 rows, H..H+W-1 cols); without them, all lines.
  propagate(g: Int8Array, seeds?: number[]): boolean {
    const W = this.W, H = this.H;
    const total = H + W;
    const queue: number[] = [];
    const inQ = new Uint8Array(total);
    let qh = 0;
    const start = seeds ?? Array.from({ length: total }, (_, i) => i);
    for (const i of start) { if (!inQ[i]) { queue.push(i); inQ[i] = 1; } }
    while (qh < queue.length) {
      const li = queue[qh++]!;
      inQ[li] = 0;
      if (li < H) {
        const r = li;
        const line = g.subarray(r * W, (r + 1) * W);
        const f = lineForced(line, this.rows[r]!);
        if (f === null) return false;
        for (let c = 0; c < W; c++) {
          if (line[c] === -1 && f[c] !== -1) {
            line[c] = f[c]!;
            const ci = H + c;
            if (!inQ[ci]) { queue.push(ci); inQ[ci] = 1; }
          }
        }
      } else {
        const c = li - H;
        const line = new Int8Array(H);
        for (let r = 0; r < H; r++) line[r] = g[r * W + c]!;
        const f = lineForced(line, this.cols[c]!);
        if (f === null) return false;
        for (let r = 0; r < H; r++) {
          if (g[r * W + c] === -1 && f[r] !== -1) {
            g[r * W + c] = f[r]!;
            if (!inQ[r]) { queue.push(r); inQ[r] = 1; }
          }
        }
      }
    }
    return true;
  }

  isSolved(g: Int8Array): boolean {
    for (let i = 0; i < g.length; i++) if (g[i] === -1) return false;
    return true;
  }

  solve(): Int8Array {
    const g = this.grid.slice();
    const res = this.dfs(g, 0);
    if (process.env.DEBUG_SOLVER) console.error('nodes', this.nodes, 'exhausted', this.exhausted, 'solved', res !== null);
    if (res !== null) return res;
    // Fallback: best-effort propagated grid, unknowns as empty (valid format).
    const h = this.grid.slice();
    this.propagate(h);
    for (let i = 0; i < h.length; i++) if (h[i] === -1) h[i] = 0;
    return h;
  }

  dfs(g: Int8Array, depth: number, seeds?: number[]): Int8Array | null {
    this.nodes++;
    if (this.nodes > this.nodeBudget) { this.exhausted = true; return null; }
    if (!this.propagate(g, seeds)) return null;
    if (this.isSolved(g)) return g;
    // Choose a branching line: among the lines with the fewest unknown
    // cells, take the one with the fewest placements (>1). Counting
    // placements for every line at every node is too slow, so only the
    // ten most-constrained lines (by unknown count) are counted.
    const W = this.W, H = this.H;
    const cand: { kind: number; idx: number; unk: number }[] = [];
    for (let r = 0; r < H; r++) {
      let unk = 0;
      for (let c = 0; c < W; c++) if (g[r * W + c] === -1) unk++;
      if (unk) cand.push({ kind: 0, idx: r, unk });
    }
    for (let c = 0; c < W; c++) {
      let unk = 0;
      for (let r = 0; r < H; r++) if (g[r * W + c] === -1) unk++;
      if (unk) cand.push({ kind: 1, idx: c, unk });
    }
    cand.sort((a, b) => a.unk - b.unk);
    let bestKind = 0;
    let bestIdx = -1;
    let bestCount = Infinity;
    let bestLine: Int8Array | null = null;
    for (const s of cand.slice(0, 10)) {
      let line: Int8Array;
      if (s.kind === 0) line = g.subarray(s.idx * W, (s.idx + 1) * W).slice();
      else { line = new Int8Array(H); for (let r = 0; r < H; r++) line[r] = g[r * W + s.idx]!; }
      const clue = s.kind === 0 ? this.rows[s.idx]! : this.cols[s.idx]!;
      const cnt = countPlacements(line, clue, 5000);
      if (cnt < bestCount) { bestCount = cnt; bestKind = s.kind; bestIdx = s.idx; bestLine = line; }
      if (cnt <= 2) break;
    }
    if (bestIdx < 0 || bestLine === null) return null;
    if (bestCount > 2000) {
      // Too many placements to enumerate: branch on one unknown cell of
      // this line, filled first (density is ~0.5-0.6).
      let pos = -1;
      for (let p = 0; p < bestLine.length; p++) if (bestLine[p] === -1) { pos = p; break; }
      if (pos < 0) return null;
      for (const v of [1, 0]) {
        const child = g.slice();
        let seeds2: number[];
        if (bestKind === 0) { child[bestIdx * W + pos] = v; seeds2 = [bestIdx, H + pos]; }
        else { child[pos * W + bestIdx] = v; seeds2 = [pos, H + bestIdx]; }
        const res = this.dfs(child, depth + 1, seeds2);
        if (res !== null) return res;
        if (this.exhausted) return null;
      }
      return null;
    }
    const clue = bestKind === 0 ? this.rows[bestIdx]! : this.cols[bestIdx]!;
    const placements = enumeratePlacements(bestLine, clue, bestCount + 1);
    for (const pl of placements) {
      const child = g.slice();
      const seeds2: number[] = [];
      if (bestKind === 0) {
        for (let c = 0; c < W; c++) { if (child[bestIdx * W + c] !== pl[c]) seeds2.push(H + c); child[bestIdx * W + c] = pl[c]!; }
      } else {
        for (let r = 0; r < H; r++) { if (child[r * W + bestIdx] !== pl[r]) seeds2.push(r); child[r * W + bestIdx] = pl[r]!; }
      }
      const res = this.dfs(child, depth + 1, seeds2);
      if (res !== null) return res;
      if (this.exhausted) return null;
    }
    return null;
  }
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < H!; r++) rows.push(lines[1 + r]!.trim().split(/\s+/).filter((s) => s !== '').map(Number));
  for (let c = 0; c < W!; c++) cols.push(lines[1 + H! + c]!.trim().split(/\s+/).filter((s) => s !== '').map(Number));
  return new Puzzle(W!, H!, rows, cols);
}

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const sol = puzzle.solve();
  const rows: string[] = [];
  for (let r = 0; r < puzzle.H; r++) {
    let s = '';
    for (let c = 0; c < puzzle.W; c++) s += sol[r * puzzle.W + c] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
