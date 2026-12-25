// Checks predict.js against the Python predictions in data/parity_cases.json
// (written by tests/make_parity_cases.py). Run from the repo root: node tests/parity.js
const fs = require("fs");
const G = require("../predict.js");

const model = G.prepare(JSON.parse(fs.readFileSync("model.json", "utf8")));
const { cases } = JSON.parse(fs.readFileSync("data/parity_cases.json", "utf8"));
const argmax = (a) => a.indexOf(Math.max(...a));
const centre = (a) => { const m = a.reduce((x, y) => x + y, 0) / a.length; return a.map((v) => v - m); };

let sameClean = 0, sameStats = 0, sameExport = 0, sameFull = 0, maxDiff = 0;
const bad = [];
for (const k of cases) {
  if (G.clean(k.lyrics) === k.clean) sameClean++; else if (bad.length < 3) bad.push(k.id);
  const r = G.predict(model, k.lyrics);
  const st = model.statCols.map((c) => r.stats[c]);
  if (st.every((v, j) => Math.abs(v - k.stats_site[j]) < 1e-9)) sameStats++;
  const a = centre(r.logits), b = centre(k.logits_export);
  maxDiff = Math.max(maxDiff, ...a.map((v, j) => Math.abs(v - b[j])));
  if (argmax(r.logits) === argmax(k.logits_export)) sameExport++;
  if (argmax(r.logits) === argmax(k.logits_full)) sameFull++;
}
const n = cases.length, pct = (x) => `${x}/${n} (${(100 * x / n).toFixed(1)}%)`;
console.log("cleaned text identical to Python:", pct(sameClean), bad.length ? "e.g. ids " + bad.join(", ") : "");
console.log("statistics identical:            ", pct(sameStats));
console.log("same genre as Python export:     ", pct(sameExport), "| max logit difference", maxDiff.toExponential(2));
console.log("same genre as full Python model: ", pct(sameFull));
process.exit(sameExport === n ? 0 : 1);
