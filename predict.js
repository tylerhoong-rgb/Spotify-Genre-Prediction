// Browser (and Node) port of the version 2 notebook's cleaning, lyric statistics, TF-IDF 1-2-grams
// and logistic regression. The model lives in model.json, written by export_model.py.
(function (root) {
  // Python's \w, \d and \b are Unicode-aware; these match them.
  const W = "[\\p{L}\\p{N}_]";
  const SINGER_LABEL = /^[ \t]*[A-Z][A-Za-z'&.-]*(?:[ \t]+[A-Z][A-Za-z'&.-]*){0,2}[ \t]*:[ \t]*/gmu;
  const CREDIT_LINE = new RegExp("^[ \\t]*(?:music|lyrics|words|written|composed|arranged|produced)" +
    "(?:[ \\t]+(?:and|&)[ \\t]+" + W + "+)?(?:[ \\t]+by)?[ \\t]*:.*$", "gmiu");
  const BRACKET_TAG = /\[[^\]]*\]/gu;
  const SECTION_LINE = /^[ \t]*(?:pre-?chorus|chorus|verse|bridge|intro|outro|hook|refrain|interlude|instrumental|solo)(?:[ \t]+(?:\p{Nd}+x?|x\p{Nd}+|\p{Nd}+))?[ \t]*:?[ \t]*$/gmu;
  const STAGE_DIRECTION = /\((?:repeat|chorus|verse|bridge|instrumental|solo|intro|outro|hook|refrain|spoken|x ?\p{Nd}|\p{Nd}+ ?x)[^)]*\)/gu;
  const INSTRUMENTAL = new RegExp("(?<!" + W + ")instrumental(?!" + W + ")", "gu");
  const INNER_APOSTROPHE = /(?<=[a-z])'(?=[a-z])/g;

  // Same steps, same order as clean_song in the notebook. Returns the cleaned lines.
  function cleanLines(text) {
    let t = String(text).replace(/\\n/g, "\n").replace(/\\r/g, "\n").replace(/\\"/g, '"');
    t = t.replace(SINGER_LABEL, " ");      // PHANTOM:, Madame Giry:  (needs the capitals, so before lowercasing)
    t = t.replace(CREDIT_LINE, " ");       // Written by: ...
    t = t.toLowerCase();
    t = t.replace(BRACKET_TAG, " ");       // [Chorus], [Layzie Bone]
    t = t.replace(SECTION_LINE, " ");      // bare "Chorus", "Solo" lines
    t = t.replace(STAGE_DIRECTION, " ");   // (repeat x2), (chorus)
    t = t.replace(INSTRUMENTAL, " ");
    t = t.replace(/[\u2018\u2019]/g, "'");
    t = t.replace(INNER_APOSTROPHE, "");   // don't -> dont
    t = t.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
    t = t.replace(/[^a-z\n]+/g, " ");
    return t.split("\n").map((l) => l.split(" ").filter(Boolean).join(" ")).filter(Boolean);
  }

  function clean(text) { return cleanLines(text).join(" "); }

  // FNV-1a, 32-bit, over the n-gram's bytes (all ASCII after cleaning)
  function fnv1a(s) {
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return h >>> 0;
  }

  function bytes(b64) {
    if (typeof Buffer !== "undefined") { const b = Buffer.from(b64, "base64"); return new Uint8Array(b.buffer, b.byteOffset, b.length); }
    const s = atob(b64), out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  const typed = (b64, T) => { const b = bytes(b64); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };

  function prepare(json) {
    const termIndex = new Map();
    json.terms.forEach((t, i) => termIndex.set(t, i));
    // Hashes of the n-grams that were dropped: only their idf is kept, for the TF-IDF normalisation
    const raw = bytes(json.other_hashes), hashes = new Uint32Array(json.other_count);
    for (let i = 0, n = 0, prev = 0; n < hashes.length; n++) {
      let cur = 0, shift = 0, b;
      do { b = raw[i++]; cur += (b & 0x7f) * 2 ** shift; shift += 7; } while (b & 0x80);
      prev += cur; hashes[n] = prev;
    }
    const C = json.classes.length;
    const q = typed(json.coef, Int16Array), coef = new Float64Array(q.length);
    for (let i = 0; i < q.length; i++) coef[i] = q[i] * json.coef_scale;
    return {
      classes: json.classes, C,
      intercept: json.intercept,
      terms: json.terms, termIndex,
      idf: typed(json.idf, Float32Array),
      coef,
      hashes, otherIdf: bytes(json.other_idf), idfLo: json.other_idf_lo, idfStep: json.other_idf_step,
      statCols: json.stat_cols, statCoef: json.stat_coef, statMean: json.stat_mean, statScale: json.stat_scale,
      stop: new Set(json.stop), english: new Set(json.english),
      testScores: json.test_scores,
    };
  }

  function otherIdf(m, gram) {
    const h = fnv1a(gram);
    let lo = 0, hi = m.hashes.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1, v = m.hashes[mid];
      if (v === h) return m.idfLo + m.otherIdf[mid] * m.idfStep;
      if (v < h) lo = mid + 1; else hi = mid - 1;
    }
    return 0;
  }

  // The 8 lyric statistics, in the order of stat_cols
  function stats(m, lines) {
    const toks = lines.join(" ").split(" ");
    const n = toks.length, counts = new Map();
    for (const l of lines) counts.set(l, (counts.get(l) || 0) + 1);
    let repeated = 0; for (const c of counts.values()) if (c > 1) repeated += c;
    let chars = 0, stop = 0, eng = 0;
    for (const w of toks) { chars += w.length; if (m.stop.has(w)) stop++; if (m.english.has(w)) eng++; }
    return {
      n_words: n, n_lines: lines.length, words_per_line: n / lines.length,
      type_token_ratio: new Set(toks).size / n, repeated_line_share: repeated / lines.length,
      mean_word_len: chars / n, stopword_share: stop / n, english_share: eng / n,
    };
  }

  // Returns null if nothing is left after cleaning.
  function predict(m, text) {
    const lines = cleanLines(text);
    if (!lines.length) return null;
    const toks = lines.join(" ").split(" ");
    const grams = new Map();
    const add = (g) => grams.set(g, (grams.get(g) || 0) + 1);
    for (let i = 0; i < toks.length; i++) { add(toks[i]); if (i + 1 < toks.length) add(toks[i] + " " + toks[i + 1]); }

    const kept = [];
    let norm2 = 0, matched = 0;
    for (const [g, c] of grams) {
      const tf = 1 + Math.log(c);
      const i = m.termIndex.get(g);
      let v;
      if (i !== undefined) { v = tf * m.idf[i]; kept.push([i, v]); }
      else { const idf = otherIdf(m, g); if (!idf) continue; v = tf * idf; }
      norm2 += v * v; matched++;
    }

    const C = m.C, logits = Array.from(m.intercept);
    const norm = Math.sqrt(norm2) || 1;
    for (const [i, v] of kept) { const x = v / norm; for (let c = 0; c < C; c++) logits[c] += x * m.coef[i * C + c]; }
    const st = stats(m, lines);
    m.statCols.forEach((name, j) => {
      let x = st[name];
      if (j < 2) x = Math.log1p(x);                // n_words and n_lines enter on a log scale
      x = (x - m.statMean[j]) / m.statScale[j];
      for (let c = 0; c < C; c++) logits[c] += x * m.statCoef[j][c];
    });

    const mx = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - mx));
    const sum = exps.reduce((a, b) => a + b, 0);
    const ranked = m.classes
      .map((genre, c) => ({ genre, c, p: exps[c] / sum, logit: logits[c] }))
      .sort((a, b) => b.p - a.p);

    // Per-word/phrase contribution to one genre's score, relative to the average genre
    function topWords(c, n = 6) {
      return kept.map(([i, v]) => ({ word: m.terms[i], weight: (v / norm) * m.coef[i * C + c] }))
        .sort((a, b) => b.weight - a.weight).slice(0, n);
    }
    return { ranked, topWords, matchedTerms: matched, stats: st, logits };
  }

  const api = { clean, cleanLines, prepare, predict, fnv1a };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GenrePredictor = api;
})(typeof self !== "undefined" ? self : this);
