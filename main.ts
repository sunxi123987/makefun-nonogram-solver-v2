// Nonogram solver v2: exact line propagation + loopy belief propagation with
// decimation and backtracking. Written from scratch for the make.fun
// nonogram-solver-01-run-20261202 competition.
//
// Method:
//  1. Exact DP line solving (forward/backward placement DP) to a fixed point.
//  2. Small puzzles: depth-first search over the propagated grid.
//  3. Large puzzles: loopy belief propagation over the row/column factor graph.
//     Each line factor is solved exactly by a weighted forward/backward DP that
//     returns per-cell marginals given the perpendicular messages; messages are
//     damped log-odds. After BP settles, the most confident cells are fixed in
//     a batch (decimation), propagation resumes, and BP re-runs warm. Wrong
//     batches are undone by backtracking: the least confident cells of the
//     batch are flipped one at a time.
//  All budgets are counted in work units (line solves / BP sweeps), never wall
//  time, so two runs write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0, FIL = 1, EMP = 2;
const EPS = 1e-9;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const logit = (p) => Math.log(p / (1 - p));

// ---------- parsing ----------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = [], cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function lineClueOf(cells, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puz, grid) {
  const { W, H, rows, cols } = puz;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x] === FIL ? 1 : 0;
    if (!same(lineClueOf(buf, W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x] === FIL ? 1 : 0;
    if (!same(lineClueOf(buf, H), cols[x])) return false;
  }
  return true;
}

// ---------- scratch buffers ----------

function makeScratch(puz) {
  const { W, H, rows, cols } = puz;
  const Lmax = Math.max(W, H);
  let maxK = 0;
  for (const c of rows) if (c.length > maxK) maxK = c.length;
  for (const c of cols) if (c.length > maxK) maxK = c.length;
  const S = Lmax + 1;
  return {
    S, Lmax, maxK,
    // exact solver
    fwd: new Uint8Array((maxK + 1) * S),
    bwd: new Uint8Array((maxK + 1) * S),
    pf: new Int32Array(S), pe: new Int32Array(S),
    buf: new Int8Array(Lmax), out: new Int8Array(Lmax),
    diff: new Int32Array(S),
    rdAll: new Uint8Array(H).fill(1), cdAll: new Uint8Array(W).fill(1),
    rd: new Uint8Array(H), cd: new Uint8Array(W),
    // belief propagation
    G: new Float64Array((maxK + 1) * S),
    B: new Float64Array((maxK + 1) * S),
    logSG: new Float64Array(maxK + 1),
    logSB: new Float64Array(maxK + 1),
    lP: new Float64Array(S), lQ: new Float64Array(S),
    p: new Float64Array(Lmax),
    m: new Float64Array(Lmax),
    fdiff: new Float64Array(S),
    logPre: new Float64Array((maxK + 1) * S),
    logSuf: new Float64Array((maxK + 1) * S),
  };
}

// ---------- exact line solving ----------
// solveLine(line, clue, out, sc): every cell the line's placements agree on.
// line/out are Int8Array of length L (0 unknown, 1 filled, 2 empty).
// Returns false on contradiction.
function solveLine(line, clue, out, sc) {
  const L = line.length, k = clue.length, S = sc.S;
  const fwd = sc.fwd, bwd = sc.bwd, pf = sc.pf, pe = sc.pe;
  pf[0] = 0; pe[0] = 0;
  for (let i = 0; i < L; i++) {
    pf[i + 1] = pf[i] + (line[i] === FIL ? 1 : 0);
    pe[i + 1] = pe[i] + (line[i] === EMP ? 1 : 0);
  }
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const noE = (a, b) => pe[b] - pe[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * S;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = (fwd[base + i - 1] === 1 && line[i - 1] !== FIL) ? 1 : 0;
      if (!ok && i >= len && noE(i - len, i)) {
        if (j === 1) ok = fwd[i - len] === 1 ? 1 : 0;
        else if (i - len >= 1 && line[i - len - 1] !== FIL && fwd[(j - 1) * S + i - len - 1] === 1) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * S + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * S + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * S;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = (line[i] !== FIL && bwd[base + i + 1] === 1) ? 1 : 0;
      if (!ok && i + len <= L && noE(i, i + len)) {
        if (j === k - 1) ok = bwd[k * S + i + len] === 1 ? 1 : 0;
        else if (i + len < L && line[i + len] !== FIL && bwd[(j + 1) * S + i + len + 1] === 1) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  // cells every placement leaves empty
  const diff = sc.diff;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== FIL && fwd[j * S + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * S + e] === 1 : (e < L && line[e] !== FIL && bwd[(j + 1) * S + e + 1] === 1);
      if (!right) continue;
      diff[s]++; diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    if (line[c] !== UNK) { out[c] = line[c]; continue; }
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + c] === 1 && bwd[j * S + c + 1] === 1) { canEmpty = true; break; }
    }
    if (!canFill && !canEmpty) return false;
    out[c] = canFill ? (canEmpty ? UNK : FIL) : EMP;
  }
  return true;
}

// ---------- propagation to a fixed point ----------
// rowDirty/colDirty: Uint8Array flags, or null for all lines dirty.
// Returns { status: 'solved' | 'stuck' | 'contradiction', over: bool }.
function propagate(puz, grid, sc, work, rowDirty, colDirty) {
  const { W, H, rows, cols } = puz;
  const rd = rowDirty || sc.rdAll;
  const cd = colDirty || sc.cdAll;
  if (!rowDirty) sc.rdAll.fill(1);
  if (!colDirty) sc.cdAll.fill(1);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { sc.buf[x] = grid[y * W + x]; if (sc.buf[x] === UNK) unk++; }
      if (unk === 0) continue;
      if (++work.count > work.max) return { status: 'stuck', over: true };
      if (!solveLine(sc.buf.subarray(0, W), rows[y], sc.out.subarray(0, W), sc)) return { status: 'contradiction', over: false };
      for (let x = 0; x < W; x++) {
        if (sc.out[x] !== sc.buf[x]) { grid[y * W + x] = sc.out[x]; cd[x] = 1; changed = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { sc.buf[y] = grid[y * W + x]; if (sc.buf[y] === UNK) unk++; }
      if (unk === 0) continue;
      if (++work.count > work.max) return { status: 'stuck', over: true };
      if (!solveLine(sc.buf.subarray(0, H), cols[x], sc.out.subarray(0, H), sc)) return { status: 'contradiction', over: false };
      for (let y = 0; y < H; y++) {
        if (sc.out[y] !== sc.buf[y]) { grid[y * W + x] = sc.out[y]; rd[y] = 1; changed = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) return { status: 'stuck', over: false };
  return { status: verify(puz, grid) ? 'solved' : 'contradiction', over: false };
}

// ---------- depth-first search (small puzzles) ----------

function pickBranch(puz, grid) {
  const { W, H } = puz;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNK) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNK) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

function dfs(puz, grid, sc, work, bel) {
  const r = propagate(puz, grid, sc, work, null, null);
  if (r.status === 'contradiction') return null;
  if (r.over) { work.cut = true; return null; }
  if (r.status === 'solved') return grid;
  let cell = -1, firstVal = FIL;
  if (bel) {
    let best = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNK) continue;
      const c = Math.abs(bel[i] - 0.5);
      if (c > best) { best = c; cell = i; }
    }
    if (cell >= 0) firstVal = bel[cell] > 0.5 ? FIL : EMP;
  }
  if (cell < 0) cell = pickBranch(puz, grid);
  if (cell < 0) return null;
  const order = firstVal === FIL ? [FIL, EMP] : [EMP, FIL];
  for (const v of order) {
    const g2 = grid.slice();
    g2[cell] = v;
    const res = dfs(puz, g2, sc, work, bel);
    if (res) return res;
    if (work.count > work.max) { work.cut = true; return null; }
  }
  return null;
}

// ---------- belief propagation ----------
// lineMarginals(clue, p, L, sc): per-cell probability of filled under the line
// constraint, priors p[i] in (0,1). Weighted forward/backward DP, rows
// normalised with tracked log-scales so extreme priors cannot underflow.
// Returns sc.m (Float64Array length L).
function lineMarginals(clue, p, L, sc) {
  const k = clue.length, S = sc.S;
  const G = sc.G, B = sc.B, lP = sc.lP, lQ = sc.lQ;
  lP[0] = 0; lQ[0] = 0;
  for (let i = 0; i < L; i++) { lP[i + 1] = lP[i] + Math.log(p[i]); lQ[i + 1] = lQ[i] + Math.log(1 - p[i]); }
  let mx = 0;
  for (let i = 0; i <= L; i++) { const v = Math.exp(lQ[i]); G[i] = v; if (v > mx) mx = v; }
  for (let i = 0; i <= L; i++) G[i] /= mx;
  sc.logSG[0] = Math.log(mx);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * S, pbase = (j - 1) * S;
    G[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = G[base + i - 1] * (1 - p[i - 1]);
      if (i >= len) {
        const b = j === 1 ? G[i - len] : (i - len >= 1 ? G[pbase + i - len - 1] * (1 - p[i - len - 1]) : 0);
        v += b * Math.exp(lP[i] - lP[i - len]);
      }
      G[base + i] = v;
    }
    mx = 0;
    for (let i = 0; i <= L; i++) { const v = G[base + i]; if (v > mx) mx = v; }
    for (let i = 0; i <= L; i++) G[base + i] /= mx;
    sc.logSG[j] = sc.logSG[j - 1] + Math.log(mx);
  }
  for (let i = L; i >= 0; i--) B[k * S + i] = Math.exp(lQ[L] - lQ[i]);
  mx = 0;
  for (let i = 0; i <= L; i++) { const v = B[k * S + i]; if (v > mx) mx = v; }
  for (let i = 0; i <= L; i++) B[k * S + i] /= mx;
  sc.logSB[k] = Math.log(mx);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * S, nbase = (j + 1) * S;
    B[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = B[base + i + 1] * (1 - p[i]);
      if (i + len <= L) {
        const a = j === k - 1 ? B[k * S + i + len] : (i + len < L ? B[nbase + i + len + 1] * (1 - p[i + len]) : 0);
        v += a * Math.exp(lP[i + len] - lP[i]);
      }
      B[base + i] = v;
    }
    mx = 0;
    for (let i = 0; i <= L; i++) { const v = B[base + i]; if (v > mx) mx = v; }
    for (let i = 0; i <= L; i++) B[base + i] /= mx;
    sc.logSB[j] = sc.logSB[j + 1] + Math.log(mx);
  }
  const logZ = Math.log(G[k * S + L]) + sc.logSG[k];
  // Precompute log-prefix / log-suffix per (block, start) once, so the inner
  // loop below is a single exp() of a sum.
  const logPre = sc.logPre, logSuf = sc.logSuf;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s <= L; s++) {
      let pre, lsg;
      if (j === 0) { pre = G[s]; lsg = sc.logSG[0]; }
      else {
        if (s < 1) { logPre[j * S + s] = -Infinity; continue; }
        pre = G[j * S + s - 1] * (1 - p[s - 1]); lsg = sc.logSG[j];
      }
      logPre[j * S + s] = pre > 0 ? Math.log(pre) + lsg : -Infinity;
    }
    for (let e = 0; e <= L; e++) {
      let suf, lsb;
      if (j === k - 1) { suf = B[k * S + e]; lsb = sc.logSB[k]; }
      else {
        if (e >= L) { logSuf[j * S + e] = -Infinity; continue; }
        suf = B[(j + 1) * S + e + 1] * (1 - p[e]); lsb = sc.logSB[j + 1];
      }
      logSuf[j * S + e] = suf > 0 ? Math.log(suf) + lsb : -Infinity;
    }
  }
  const diff = sc.fdiff;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const lp = logPre[j * S + s];
      if (lp === -Infinity) continue;
      const ls = logSuf[j * S + s + len];
      if (ls === -Infinity) continue;
      const c = Math.exp(lp + (lP[s + len] - lP[s]) + ls - logZ);
      diff[s] += c; diff[s + len] -= c;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) { run += diff[c]; sc.m[c] = clamp(run, 0, 1); }
  return sc.m;
}

// One BP sweep: rows then columns. Returns the largest belief change.
function bpSweep(puz, grid, msgR, msgC, sc, damp) {
  const { W, H, rows, cols } = puz;
  let maxDelta = 0;
  for (let y = 0; y < H; y++) {
    const p = sc.p;
    let unk = 0;
    for (let x = 0; x < W; x++) {
      const cell = y * W + x, g = grid[cell];
      if (g === UNK) unk++;
      p[x] = g === FIL ? 1 - EPS : g === EMP ? EPS : sigmoid(msgC[cell]);
    }
    if (unk === 0) continue;
    const m = lineMarginals(rows[y], p, W, sc);
    for (let x = 0; x < W; x++) {
      const cell = y * W + x;
      if (grid[cell] !== UNK) continue;
      const old = msgR[cell];
      let nm = logit(clamp(m[x], EPS, 1 - EPS)) - msgC[cell];
      nm = clamp(nm, -30, 30);
      const nv = old + damp * (nm - old);
      msgR[cell] = nv;
      const d = Math.abs(sigmoid(nv + msgC[cell]) - sigmoid(old + msgC[cell]));
      if (d > maxDelta) maxDelta = d;
    }
  }
  for (let x = 0; x < W; x++) {
    const p = sc.p;
    let unk = 0;
    for (let y = 0; y < H; y++) {
      const cell = y * W + x, g = grid[cell];
      if (g === UNK) unk++;
      p[y] = g === FIL ? 1 - EPS : g === EMP ? EPS : sigmoid(msgR[cell]);
    }
    if (unk === 0) continue;
    const m = lineMarginals(cols[x], p, H, sc);
    for (let y = 0; y < H; y++) {
      const cell = y * W + x;
      if (grid[cell] !== UNK) continue;
      const old = msgC[cell];
      let nm = logit(clamp(m[y], EPS, 1 - EPS)) - msgR[cell];
      nm = clamp(nm, -30, 30);
      const nv = old + damp * (nm - old);
      msgC[cell] = nv;
      const d = Math.abs(sigmoid(nv + msgR[cell]) - sigmoid(old + msgR[cell]));
      if (d > maxDelta) maxDelta = d;
    }
  }
  return maxDelta;
}

function runBP(puz, grid, msgR, msgC, sc, work, maxSweeps) {
  let sweeps = 0;
  for (; sweeps < maxSweeps; sweeps++) {
    const d = bpSweep(puz, grid, msgR, msgC, sc, 0.5);
    work.count += puz.W + puz.H;
    if (d < 1e-3) break;
    if (work.count > work.max) break;
  }
  return sweeps;
}

// ---------- per-puzzle driver ----------

function bestEffort(puz, grid, msgR, msgC) {
  const { W, H } = puz;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let line = '';
    for (let x = 0; x < W; x++) {
      const cell = y * W + x;
      line += grid[cell] === FIL || (grid[cell] === UNK && msgR && msgR[cell] + msgC[cell] > 0) ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

// Backtrack: flip exactly one cell of the top choice point — the next
// least-confident cell not yet tried flipped — and leave the rest of the
// batch at their believed values. Flipping several at once would corrupt
// correct cells, so one at a time; when every cell has been tried flipped
// the choice point is exhausted and the search unwinds a level.
// Returns false when the search is exhausted.
function backtrack(grid, stack) {
  while (stack.length > 0) {
    const cp = stack[stack.length - 1];
    if (cp.nextFlip >= cp.batch.length) { stack.pop(); continue; }
    grid.set(cp.snap);
    const f = cp.nextFlip;
    for (let i = 0; i < cp.batch.length; i++) {
      const b = cp.batch[i];
      grid[b.cell] = i === f ? (b.val === FIL ? EMP : FIL) : b.val;
    }
    cp.nextFlip = f + 1;
    return true;
  }
  return false;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) n++;
  return n;
}

function solvePuzzle(puz, budgets) {
  const { W, H } = puz;
  const N = W * H;
  const grid = new Int8Array(N);
  const sc = makeScratch(puz);
  const work = { count: 0, max: budgets.workMax };
  const msgR = new Float64Array(N), msgC = new Float64Array(N);
  const done = (g, solved) => ({ text: bestEffort(puz, g, msgR, msgC), solved, work: work.count });

  // All DFS attempts in this puzzle draw from one shared work pool, so a
  // single unsatisfiable residual cannot burn the whole budget. runDfs
  // returns { sol, cut }: cut means the budget ran out (inconclusive);
  // sol null with cut false means the tree was fully searched: proven
  // unsatisfiable.
  let dfsLeft = budgets.dfsTotal;
  const runDfs = (grid0) => {
    if (dfsLeft <= 0) return { sol: null, cut: true };
    const w2 = { count: 0, max: Math.min(budgets.dfsWork, dfsLeft), cut: false };
    const bel = new Float64Array(N);
    for (let i = 0; i < N; i++) bel[i] = grid0[i] === UNK ? sigmoid(msgR[i] + msgC[i]) : 0.5;
    const sol = dfs(puz, grid0.slice(), sc, w2, bel);
    dfsLeft -= w2.count;
    return { sol, cut: w2.cut };
  };

  // Phase 0: propagate.
  const r0 = propagate(puz, grid, sc, work, null, null);
  if (r0.status === 'solved') return done(grid, true);
  if (r0.status === 'contradiction') return done(grid, false);

  // DFS finisher: complete and fast once the residual is small. Called
  // whenever the residual is small; the shared pool bounds the waste.
  const tryDfs = () => {
    if (countUnknown(grid) > budgets.dfsMaxUnk) return { sol: null, cut: true };
    return runDfs(grid);
  };
  let r = tryDfs();
  if (r.sol) return done(r.sol, true);

  // Phase 2: BP + decimation with backtracking.
  const stack = [];
  let warm = false;
  let rounds = 0;
  let allDirty = true; // first propagate after a backtrack solves every line
  while (work.count <= work.max && rounds <= budgets.maxRounds) {
    const pr = allDirty
      ? propagate(puz, grid, sc, work, null, null)
      : propagate(puz, grid, sc, work, sc.rd, sc.cd);
    allDirty = true;
    if (pr.status === 'solved') return done(grid, true);
    if (pr.status === 'contradiction') {
      if (!backtrack(grid, stack)) break;
      warm = false;
      continue;
    }
    if (pr.over) break;
    // Small residual: let exact search decide. A proven-unsatisfiable
    // residual means an earlier batch fixed a wrong cell, so unwind at
    // once instead of spending a BP round re-decimating the same cells.
    if (countUnknown(grid) <= budgets.dfsMaxUnk) {
      const d = tryDfs();
      if (d.sol) return done(d.sol, true);
      if (!d.cut) {
        if (!backtrack(grid, stack)) break;
        warm = false;
        continue;
      }
      // DFS budget ran out: fall through to BP.
    }
    runBP(puz, grid, msgR, msgC, sc, work, warm ? budgets.warmSweeps : budgets.coldSweeps);
    warm = true;
    if (work.count > work.max) break;
    // Rank unknown cells by confidence.
    const scored = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNK) continue;
      const b = sigmoid(msgR[i] + msgC[i]);
      scored.push({ cell: i, conf: Math.abs(b - 0.5), val: b > 0.5 ? FIL : EMP });
    }
    if (scored.length === 0) break;
    scored.sort((a, b) => b.conf - a.conf);
    let batch = scored.filter((s) => s.conf >= 0.495);
    if (batch.length === 0) {
      const k = Math.max(8, Math.min(64, Math.ceil(scored.length / 10)));
      batch = scored.slice(0, k);
    }
    // Choice point: least confident first, so backtracking flips those first.
    const cpBatch = batch.slice().sort((a, b) => a.conf - b.conf);
    stack.push({ snap: grid.slice(), batch: cpBatch, nextFlip: 0 });
    // Next propagation only needs the lines the batch touches.
    sc.rd.fill(0); sc.cd.fill(0);
    for (const b of batch) {
      grid[b.cell] = b.val;
      sc.rd[(b.cell / W) | 0] = 1;
      sc.cd[b.cell % W] = 1;
    }
    allDirty = false;
    rounds++;
  }
  return done(grid, false);
}

// ---------- main ----------

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  let solved = 0;
  for (const id of ids) {
    const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const N = puz.W * puz.H;
    const budgets = N <= 2500
      ? { workMax: 60000, coldSweeps: 25, warmSweeps: 8, maxRounds: 1000, dfsWork: 8000, dfsTotal: 120000, dfsMaxUnk: 40 }
      : { workMax: 150000, coldSweeps: 25, warmSweeps: 8, maxRounds: 2000, dfsWork: 8000, dfsTotal: 120000, dfsMaxUnk: 40 };
    const res = solvePuzzle(puz, budgets);
    if (res.solved) solved++;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), res.text);
    console.error(`${id}: ${puz.W}x${puz.H} ${res.solved ? 'solved' : 'unsolved'} work=${res.work}`);
  }
  console.error(`solved ${solved}/${ids.length}`);
}

main();
