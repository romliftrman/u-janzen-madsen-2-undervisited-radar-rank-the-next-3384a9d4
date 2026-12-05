import * as fs from "node:fs";
import * as path from "node:path";

// Logistic ranker: 22 features, L2=3.0 fit on the 12 public practice
// snapshots (full-data fit). Picks ranked by breakout probability; the
// number of picks follows the expected breakout count, and nothing is
// picked when the platform drift says the week broke out nowhere.
const W = [0.0323, 0.2847, 0.4985, 0.3333, 0.5131, -0.213, -0.1984, 0.4478, 0.2847, 0.4287, 0.3824, -0.3731, 0.305, 0.1283, -0.0091, 0.4522, 0.7374, 0.5873, -0.6343, 0.8001, 0.8079, 1.1365];
const MU = [4.5684, 4.0845, 3.9849, -0.015, -0.002, 0.037, 0.0901, 0.4346, 1.0491, 0.0525, 13.8987, 3.5728, 8.0603, 11.9316, -3.4777, -4.0612, -3.8595, -3.1792, -3.4294, -0.0027, 0.1273, 0.7394];
const SD = [1.6632, 1.9269, 1.872, 0.1232, 0.082, 0.1197, 0.3264, 0.1897, 1.729, 0.0298, 7.7481, 1.5817, 1.315, 4.0278, 1.6953, 1.9108, 2.4905, 2.4086, 2.1243, 0.132, 0.3333, 1.9706];
const B = -5.8786;

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function theilSen(d: number[]): [number, number] {
  const y = d.map((v) => Math.log(v + 1));
  const n = y.length;
  const slopes: number[] = [];
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) slopes.push((y[j] - y[i]) / (j - i));
  const s = median(slopes);
  const inter = median(y.map((v, i) => v - s * i));
  return [s, inter + s * (n - 1)];
}

// Projected 30-day visits from a starting level growing at rate g with a
// 10-day half-life on the growth.
function proj(base: number, g: number): number {
  const gc = Math.min(Math.max(g, -0.05), 0.3);
  const k = 10 / Math.LN2;
  let t = 0;
  for (let d = 1; d <= 30; d++) t += base * Math.exp(gc * k * (1 - Math.pow(0.5, d / 10)));
  return t;
}

function features(g: any, week: number): number[] {
  const d: number[] = g.daily_visits;
  const n = d.length;
  const nz = d.reduce((c, v) => c + (v > 0 ? 1 : 0), 0);
  const med3 = median(d.slice(-3));
  const med7 = median(d.slice(-7));
  const lr: number[] = [];
  for (let i = 0; i < n - 1; i++) lr.push(Math.log(d[i + 1] + 1) - Math.log(d[i] + 1));
  const gMed7 = median(lr.slice(-7));
  const gMed14 = median(lr);
  const [sTs, lvlTs] = theilSen(d);
  const [sTs7, lvlTs7] = theilSen(d.slice(-7));
  let up7 = 0;
  for (let i = 0; i < 6; i++) if (d[n - 6 + i] > d[n - 7 + i]) up7++;
  up7 /= 6;
  const spike7 = Math.log(Math.max(...d.slice(-7)) / Math.max(med7, 1));
  const fav = g.favorites / Math.max(g.visits, 1);
  const gap = 100000 - g.visits;
  const need = gap / 30;
  const lTs = Math.exp(Math.min(Math.max(lvlTs, -1), 12));
  const lTs7 = Math.exp(Math.min(Math.max(lvlTs7, -1), 12));
  const last = d[n - 1];
  return [
    Math.log1p(med3),
    Math.log1p(med7),
    Math.log1p(lTs),
    gMed7,
    gMed14,
    sTs,
    sTs7,
    up7,
    spike7,
    fav,
    g.avg_session_min,
    Math.log(g.days_since_release),
    Math.log1p(g.visits),
    nz,
    Math.log((med3 + 1) / (need + 1)),
    Math.log((lTs + 1) / (need + 1)),
    Math.log((proj(lTs, sTs) + 1) / (gap + 1)),
    Math.log((proj(lTs7, sTs7) + 1) / (gap + 1)),
    Math.log((proj(med3, gMed7) + 1) / (gap + 1)),
    week,
    g.days_since_release <= 4 ? 1 : 0,
    nz <= 4 ? Math.log1p(last) : 0,
  ];
}

function main(): void {
  // The grader mounts the case at /input and reads /output; the local
  // process driver stands those mounts in through env vars instead.
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const inFile = process.argv[2] ?? path.join(inDir, fs.readdirSync(inDir).find((f) => f.endsWith(".in"))!);
  const snap = JSON.parse(fs.readFileSync(inFile, "utf8"));
  const games: any[] = snap.games;

  // Platform drift: median log growth of the established games' daily
  // visits, first week vs last week. Viral weeks drift up, quiet weeks
  // drift down, no-breakout weeks drift down hardest.
  const vals: number[] = [];
  for (const g of games) {
    if (g.visits >= 25000) {
      const d: number[] = g.daily_visits;
      const first = d.slice(0, 7).reduce((s, v) => s + v, 0) / 7;
      const last = d.slice(-7).reduce((s, v) => s + v, 0) / 7;
      vals.push(Math.log((last + 1) / (first + 1)));
    }
  }
  vals.sort((a, b) => a - b);
  const week = vals.length ? vals[vals.length >> 1] : 0;

  let ranked: string[] = [];
  if (week >= -0.12) {
    const scored: [string, number][] = [];
    let sumP = 0;
    for (const g of games) {
      if (g.visits >= 25000) continue;
      const x = features(g, week);
      let z = B;
      for (let i = 0; i < 22; i++) z += W[i] * ((x[i] - MU[i]) / SD[i]);
      const p = 1 / (1 + Math.exp(-Math.min(Math.max(z, -30), 30)));
      sumP += p;
      scored.push([g.id, p]);
    }
    scored.sort((a, b) => b[1] - a[1]);
    let k = Math.round(sumP * 1.5);
    if (week < 0.1) k = Math.max(k, 4);
    k = Math.min(10, k);
    ranked = scored.slice(0, k).map(([id]) => id);
  }

  const id = path.basename(inFile).replace(/\.in$/, "");
  const outFile = process.argv[3] ?? path.join(outDir, id + ".out");
  fs.mkdirSync(path.dirname(outFile), { recursive: true });
  fs.writeFileSync(outFile, JSON.stringify({ ranked }) + "\n");
}

main();
