// Nonogram solver: exact line solving by automaton DP, constraint propagation, then depth-first
// search. Built for make.fun's "Build the best nonogram solver" bounty (program/v1): reads every
// <id>/puzzle.txt under the input directory and writes <id>/solution.txt under the output one.
//
// Method: each line (row or column) is solved exactly with a forward/backward DP over a small
// automaton whose states are (blocks placed, current run length); that fixes every cell that has
// the same value in all completions of the line. Deductions propagate between rows and columns
// to a fixed point. When propagation stalls, the search branches on a cell of the line with the
// fewest completions, choosing the cell whose filled/empty split of those completions is most
// even and trying the majority value first; when a line has very few completions left, it
// branches on the line's whole placements instead. Any grid satisfying every clue scores, so
// the search stops at the first solution it finds.
//
// Determinism: the program never reads the clock or any randomness. Search is bounded by a
// fixed node budget, never by time, so two runs on the same input write byte-identical output.
//
// Cell values: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line model. For a clue b[0..k-1], the automaton states are (j, r): j blocks fully placed and
// r cells of block j placed in a row (r = 0: previous cell empty, or line start). A filled step
// goes (j, r) -> (j, r+1), legal while r < b[j]; an empty step goes (j, 0) -> (j, 0) and
// (j, b[j]) -> (j+1, 0). Terminal states at the line's end: (k, 0) and (k-1, b[k-1]).
// Transitions are structural (they ignore the cell's current value), so they are precomputed
// once per clue; the DP passes then only filter steps by the cell values.
// ---------------------------------------------------------------------------

function buildModel(clue) {
  const k = clue.length;
  let maxB = 0;
  for (const b of clue) if (b > maxB) maxB = b;
  const stride = maxB + 1;
  const S = (k + 1) * stride;
  const nextF = new Int32Array(S).fill(-1);
  const nextE = new Int32Array(S).fill(-1);
  const terminal = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    const rMax = j < k ? clue[j] : 0;
    for (let r = 0; r <= rMax; r++) {
      const s = j * stride + r;
      if (j < k && r < clue[j]) nextF[s] = j * stride + (r + 1);
      if (r === 0) nextE[s] = j * stride;
      else if (j < k && r === clue[j]) nextE[s] = (j + 1) * stride;
      if ((j === k && r === 0) || (j === k - 1 && r === clue[j])) terminal[s] = 1;
    }
  }
  return { clue, k, stride, S, nextF, nextE, terminal };
}

// Scratch DP buffers, grown on demand and reused across all calls.
let bufF = null; // viability, forward  (Uint8Array, (n+1) x S)
let bufB = null; // viability, backward (Uint8Array, (n+1) x S)
let bufCF = null; // completion counts, forward  (Float64Array, (n+1) x S)
let bufCB = null; // completion counts, backward (Float64Array, (n+1) x S)

function buffers(n, S) {
  const need = (n + 1) * S;
  if (!bufF || bufF.length < need) {
    bufF = new Uint8Array(need);
    bufB = new Uint8Array(need);
    bufCF = new Float64Array(need);
    bufCB = new Float64Array(need);
  }
}

// Forward/backward viability for one line under its current cells.
// Returns false when the line has no completion.
function lineViable(cells, m) {
  const n = cells.length;
  const { S, nextF, nextE, terminal } = m;
  buffers(n, S);
  const fwd = bufF;
  const bwd = bufB;
  fwd.fill(0, 0, (n + 1) * S);
  bwd.fill(0, 0, (n + 1) * S);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = cells[i];
    const base = i * S;
    const next = (i + 1) * S;
    let any = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (v !== EMPTY) { const f = nextF[s]; if (f >= 0) { fwd[next + f] = 1; any = true; } }
      if (v !== FILLED) { const e = nextE[s]; if (e >= 0) { fwd[next + e] = 1; any = true; } }
    }
    if (!any) return false;
  }
  let anyTerm = false;
  for (let s = 0; s < S; s++) {
    if (fwd[n * S + s] && terminal[s]) { bwd[n * S + s] = 1; anyTerm = true; }
  }
  if (!anyTerm) return false;
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i];
    const base = i * S;
    const next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (v !== EMPTY) { const f = nextF[s]; if (f >= 0 && bwd[next + f]) { bwd[base + s] = 1; continue; } }
      if (v !== FILLED) { const e = nextE[s]; if (e >= 0 && bwd[next + e]) bwd[base + s] = 1; }
    }
  }
  return bwd[0] === 1;
}

// Exact deduction for one line: an Int8Array of the line's values after deduction (a cell stays
// 0 only when both values occur in some completion), or null on contradiction.
function solveLine(cells, m) {
  if (!lineViable(cells, m)) return null;
  const n = cells.length;
  const { S, nextF, nextE } = m;
  const fwd = bufF;
  const bwd = bufB;
  const out = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    const v = cells[i];
    if (v !== UNKNOWN) { out[i] = v; continue; }
    let canF = false;
    let canE = false;
    const base = i * S;
    const next = (i + 1) * S;
    for (let s = 0; s < S && !(canF && canE); s++) {
      if (!fwd[base + s] || !bwd[base + s]) continue;
      if (!canF) { const f = nextF[s]; if (f >= 0 && bwd[next + f]) canF = true; }
      if (!canE) { const e = nextE[s]; if (e >= 0 && bwd[next + e]) canE = true; }
    }
    out[i] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return out;
}

const COUNT_INF = 1e15;

// Completion statistics for one line: the total number of completions (capped at COUNT_INF)
// and, when wantMarginals, filledCount[i] = number of completions with cell i filled (capped).
function lineStats(cells, m, wantMarginals) {
  const n = cells.length;
  const { S, nextF, nextE, terminal } = m;
  buffers(n, S);
  const cf = bufCF;
  const cb = bufCB;
  cf.fill(0, 0, (n + 1) * S);
  cb.fill(0, 0, (n + 1) * S);
  cf[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = cells[i];
    const base = i * S;
    const next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const c = cf[base + s];
      if (c === 0) continue;
      if (v !== EMPTY) { const f = nextF[s]; if (f >= 0) cf[next + f] = Math.min(COUNT_INF, cf[next + f] + c); }
      if (v !== FILLED) { const e = nextE[s]; if (e >= 0) cf[next + e] = Math.min(COUNT_INF, cf[next + e] + c); }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (terminal[s]) total = Math.min(COUNT_INF, total + cf[n * S + s]);
  if (total === 0 || !wantMarginals) return { total, filledCount: null };
  for (let s = 0; s < S; s++) if (terminal[s]) cb[n * S + s] = cf[n * S + s] > 0 ? 1 : 0;
  // Backward counts: number of ways to complete from state s at position i, weighted so that
  // cf[i][s] * cb[i][s] counts the completions passing through s. cb holds plain path counts.
  for (let s = 0; s < S; s++) cb[n * S + s] = terminal[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i];
    const base = i * S;
    const next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let sum = 0;
      if (v !== EMPTY) { const f = nextF[s]; if (f >= 0) sum += cb[next + f]; }
      if (v !== FILLED) { const e = nextE[s]; if (e >= 0) sum += cb[next + e]; }
      cb[base + s] = Math.min(COUNT_INF, sum);
    }
  }
  const filledCount = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) { filledCount[i] = total; continue; }
    if (cells[i] === EMPTY) { filledCount[i] = 0; continue; }
    const base = i * S;
    const next = (i + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const c = cf[base + s];
      if (c === 0) continue;
      const f = nextF[s];
      if (f >= 0) sum += c * cb[next + f];
    }
    filledCount[i] = Math.min(COUNT_INF, sum);
  }
  return { total, filledCount };
}

// Enumerate up to `limit` completions of a line under its current cells, in a fixed order
// (filled step before empty step at every cell). Assumes at least one completion exists.
function enumerateLine(cells, m, limit) {
  if (!lineViable(cells, m)) return [];
  const n = cells.length;
  const { S, nextF, nextE, terminal } = m;
  const fwd = bufF;
  const bwd = bufB;
  const results = [];
  const cur = new Int8Array(n);
  const stack = [{ i: 0, s: 0, stage: 0 }];
  while (stack.length > 0 && results.length < limit) {
    const top = stack[stack.length - 1];
    if (top.i === n) {
      if (terminal[top.s]) results.push(cur.slice());
      stack.pop();
      continue;
    }
    const i = top.i;
    const s = top.s;
    if (top.stage === 0) {
      top.stage = 1;
      if (cells[i] !== EMPTY) {
        const f = nextF[s];
        if (f >= 0 && fwd[(i + 1) * S + f] && bwd[(i + 1) * S + f]) {
          cur[i] = FILLED;
          stack.push({ i: i + 1, s: f, stage: 0 });
          continue;
        }
      }
    }
    if (top.stage === 1) {
      top.stage = 2;
      if (cells[i] !== FILLED) {
        const e = nextE[s];
        if (e >= 0 && fwd[(i + 1) * S + e] && bwd[(i + 1) * S + e]) {
          cur[i] = EMPTY;
          stack.push({ i: i + 1, s: e, stage: 0 });
          continue;
        }
      }
    }
    stack.pop();
  }
  return results;
}

// ---------------------------------------------------------------------------
// The puzzle: grid plus per-line models, propagation over a worklist of lines.
// Lines 0..H-1 are rows, H..H+W-1 are columns.
// ---------------------------------------------------------------------------

class Solver {
  constructor(width, height, rowClues, colClues) {
    this.W = width;
    this.H = height;
    this.models = [];
    for (const c of rowClues) this.models.push(buildModel(c));
    for (const c of colClues) this.models.push(buildModel(c));
    this.scratch = new Int8Array(Math.max(width, height));
  }

  extract(grid, li) {
    const { W, H } = this;
    if (li < H) {
      for (let x = 0; x < W; x++) this.scratch[x] = grid[li * W + x];
      return W;
    }
    const x = li - H;
    for (let y = 0; y < H; y++) this.scratch[y] = grid[y * W + x];
    return H;
  }

  cellIndex(li, t) {
    return li < this.H ? li * this.W + t : t * this.W + (li - this.H);
  }

  crossLine(li, t) {
    return li < this.H ? this.H + t : t;
  }

  // Propagate to a fixed point, mutating grid; only the seed lines are solved first, then
  // whatever they change. Every line whose cells change is added to `touched` (when given):
  // those are the only lines whose completion counts can have changed.
  // Returns 'solved', 'stuck' or 'contradiction'.
  propagate(grid, seeds, touched) {
    const total = this.H + this.W;
    const queue = [];
    const inQueue = new Uint8Array(total);
    for (const li of seeds) if (!inQueue[li]) { queue.push(li); inQueue[li] = 1; }
    let head = 0;
    while (head < queue.length) {
      const li = queue[head++];
      inQueue[li] = 0;
      const n = this.extract(grid, li);
      const cells = this.scratch.slice(0, n);
      const deduced = solveLine(cells, this.models[li]);
      if (deduced === null) return 'contradiction';
      for (let t = 0; t < n; t++) {
        if (deduced[t] === cells[t]) continue;
        grid[this.cellIndex(li, t)] = deduced[t];
        const cross = this.crossLine(li, t);
        if (touched) { touched.add(li); touched.add(cross); }
        if (!inQueue[cross]) { queue.push(cross); inQueue[cross] = 1; }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  allLines() {
    const out = [];
    for (let li = 0; li < this.H + this.W; li++) out.push(li);
    return out;
  }
}

// ---------------------------------------------------------------------------
// Search: depth-first. At a stalled grid, take the line with the fewest completions; if it has
// at most PLACEMENT_LIMIT completions, branch on its placements; otherwise branch on the cell
// of that line whose filled/empty split is most even, majority value first.
// ---------------------------------------------------------------------------

const PLACEMENT_LIMIT = 64;

function search(solver, grid, budget, seeds, counts, touched) {
  const status = solver.propagate(grid, seeds, touched);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return null;
  if (budget.nodes <= 0) { budget.exhausted = true; return null; }

  // Recount only the lines propagation touched; every other line's cached count is exact,
  // since a line's count changes only when one of its own cells changes.
  const total = solver.H + solver.W;
  for (const li of touched) {
    const n = solver.extract(grid, li);
    const cells = solver.scratch.slice(0, n);
    let hasUnknown = false;
    for (let t = 0; t < n; t++) if (cells[t] === UNKNOWN) { hasUnknown = true; break; }
    counts[li] = hasUnknown ? lineStats(cells, solver.models[li], false).total : Infinity;
  }
  let bestLine = -1;
  let bestTotal = Infinity;
  for (let li = 0; li < total; li++) {
    if (counts[li] >= 2 && counts[li] < bestTotal) { bestTotal = counts[li]; bestLine = li; }
  }
  if (bestLine < 0) return null; // no line can branch, yet the grid is unfinished

  const n = solver.extract(grid, bestLine);
  const cells = solver.scratch.slice(0, n);
  const model = solver.models[bestLine];

  if (bestTotal <= PLACEMENT_LIMIT) {
    const placements = enumerateLine(cells, model, PLACEMENT_LIMIT);
    for (const p of placements) {
      if (budget.nodes <= 0) { budget.exhausted = true; return null; }
      budget.nodes--;
      const child = grid.slice();
      const seeds2 = new Set([bestLine]);
      for (let t = 0; t < n; t++) {
        child[solver.cellIndex(bestLine, t)] = p[t];
        seeds2.add(solver.crossLine(bestLine, t));
      }
      const solved = search(solver, child, budget, [...seeds2], counts.slice(), new Set(seeds2));
      if (solved) return solved;
      if (budget.exhausted) return null;
    }
    return null;
  }

  const { filledCount } = lineStats(cells, model, true);
  let bestT = -1;
  let bestSplit = -1;
  for (let t = 0; t < n; t++) {
    if (cells[t] !== UNKNOWN) continue;
    const f = filledCount[t];
    const split = Math.min(f, bestTotal - f);
    if (split > bestSplit) { bestSplit = split; bestT = t; }
  }
  if (bestT < 0) return null;
  const idx = solver.cellIndex(bestLine, bestT);
  const row = (idx / solver.W) | 0;
  const col = idx % solver.W;
  const majority = filledCount[bestT] >= bestTotal - filledCount[bestT] ? FILLED : EMPTY;
  for (const v of [majority, majority === FILLED ? EMPTY : FILLED]) {
    if (budget.nodes <= 0) { budget.exhausted = true; return null; }
    budget.nodes--;
    const child = grid.slice();
    child[idx] = v;
    const seeds2 = [row, solver.H + col];
    const solved = search(solver, child, budget, seeds2, counts.slice(), new Set(seeds2));
    if (solved) return solved;
    if (budget.exhausted) return null;
  }
  return null;
}

// Solve one puzzle. Always returns a complete grid (unknown cells left 0, written as empty):
// a well-formed answer even if the search budget runs out before a solution is found.
//
// The work budget is a single pool of search nodes shared by the whole run, spent in the
// input's order (the drawn sets list their smallest puzzles first, so the cheap points are
// banked before the large puzzles draw on what remains). Each puzzle may spend at most
// twice its area in nodes (and at most 2,000), and never more than the pool holds: the
// total work of a run is bounded by construction, with no reference to the clock.
let nodePool = 6000;

function solvePuzzle(width, height, rowClues, colClues) {
  const solver = new Solver(width, height, rowClues, colClues);
  const grid = new Int8Array(width * height);
  const allowance = Math.min(nodePool, Math.max(800, Math.min(width * height * 2, 2000)));
  const budget = { nodes: allowance, exhausted: false };
  const all = solver.allLines();
  const counts = new Float64Array(solver.H + solver.W).fill(Infinity);
  const solved = search(solver, grid, budget, all, counts, new Set(all));
  nodePool -= allowance - budget.nodes;
  if (solved) return solved;
  return grid; // partial grid from the root propagation, still a well-formed answer
}

// ---------------------------------------------------------------------------
// Input / output.
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(width, height, grid) {
  const out = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let text;
  try {
    text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const { width, height, rows, cols } = readPuzzle(text);
  let grid;
  try {
    grid = solvePuzzle(width, height, rows, cols);
  } catch {
    grid = new Int8Array(width * height); // never leave an instance unanswered
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(width, height, grid));
}
