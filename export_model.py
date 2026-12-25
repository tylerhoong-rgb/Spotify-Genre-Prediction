#!/usr/bin/env python3
"""Export the version 2 website model (TF-IDF 1-2-grams + lyric statistics + logistic regression) to model.json.

Run from the repo root after genre-prediction-v2.ipynb has written model/v2_final_*.joblib
(it also reads data/v2_final.parquet for the English word list and the pruning check):

    python export_model.py                       # defaults (60,000 n-grams with weights)
    python export_model.py --max-terms 30000     # smaller file, slightly less accurate

The full model has ~885k n-grams, too many for a web page. The export keeps weights only for the
n-grams that contribute most (weight range across genres x idf x document frequency). The TF-IDF
normalisation still has to see every in-vocabulary n-gram of a song, so the dropped n-grams are
shipped as sorted 32-bit FNV-1a hashes with a 1-byte idf each: enough to compute the norm, not to
recover the words.

It then checks the cost of pruning: the same export is built from the train-only model
(model/v2_word_tfidf.joblib, model/v2_logistic_regression.joblib) and scored on the held-out test set.

Version 1's export is kept in git history (and v1/README.md describes it).
"""
import argparse
import base64
import json
from pathlib import Path

import joblib
import numpy as np

QUANT_LO, QUANT_STEP = 1.5, 0.045  # 1-byte idf for dropped terms covers 1.5 .. 13.0


def fnv1a(s):
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def varint_deltas(sorted_u32):
    """Gaps between sorted hashes as LEB128 varints (about 2 bytes each instead of 4)."""
    out = bytearray()
    prev = 0
    for h in sorted_u32.tolist():
        d = h - prev
        prev = h
        while d >= 0x80:
            out.append((d & 0x7F) | 0x80)
            d >>= 7
        out.append(d)
    return bytes(out)


def english_words():
    import nltk
    from nltk.corpus import stopwords, words, wordnet
    from nltk.stem import WordNetLemmatizer

    for pkg in ("stopwords", "wordnet", "words"):
        nltk.download(pkg, quiet=True)
    stop = set(stopwords.words("english"))
    english = {w.lower() for w in words.words()} | {w.lower() for w in wordnet.all_lemma_names()} | stop
    lem = WordNetLemmatizer()

    def is_english(w):  # same test as the notebook's cleaning step
        return w in english or lem.lemmatize(w, "v") in english or lem.lemmatize(w, "n") in english

    return sorted(stop), is_english


def build(vec, clf, scaler, stat_cols, n_docs, max_terms):
    assert type(clf).__name__ == "LogisticRegression"
    assert vec.ngram_range == (1, 2) and vec.norm == "l2" and vec.sublinear_tf and not vec.lowercase
    terms = vec.get_feature_names_out()
    n_t = len(terms)
    W = clf.coef_[:, :n_t].astype(np.float64)
    W_stats = clf.coef_[:, n_t:].astype(np.float64)
    assert W_stats.shape[1] == len(stat_cols)
    # Softmax is unchanged by adding the same number to every genre's weight, so centre each term's
    # weights: a term's influence is then its spread across genres, and dropping it loses only that.
    Wc = W - W.mean(axis=0)
    intercept = clf.intercept_
    idf = vec.idf_
    doc_freq = (n_docs + 1) / np.exp(idf - 1) - 1
    importance = np.ptp(W, axis=0) * idf * doc_freq
    keep = np.sort(np.argsort(importance)[::-1][:max_terms])
    drop = np.setdiff1d(np.arange(n_t), keep)

    hashes = np.array([fnv1a(t) for t in terms[drop]], dtype=np.uint32)
    q = np.clip(np.round((idf[drop] - QUANT_LO) / QUANT_STEP), 0, 255).astype(np.uint8)
    order = np.argsort(hashes, kind="stable")
    hashes, q = hashes[order], q[order]
    uniq = np.r_[True, hashes[1:] != hashes[:-1]][: len(hashes)]  # a rare collision keeps one of the idfs

    coef_scale = np.abs(Wc[:, keep]).max() / 32767
    coef_q = np.round(Wc[:, keep].T / coef_scale).astype(np.int16)  # (kept terms, classes)

    return {
        "version": 2,
        "classes": [str(c) for c in clf.classes_],
        "intercept": np.round(intercept, 6).tolist(),
        "terms": terms[keep].tolist(),
        "idf": b64(idf[keep].astype(np.float32)),
        "coef": b64(coef_q),
        "coef_scale": float(coef_scale),
        "stat_cols": list(stat_cols),
        "stat_coef": np.round(W_stats.T, 6).tolist(),  # (stats, classes)
        "stat_mean": scaler.mean_.tolist(),
        "stat_scale": scaler.scale_.tolist(),
        "stat_log1p": list(stat_cols[:2]),
        "other_hashes": b64(np.frombuffer(varint_deltas(hashes[uniq]), dtype=np.uint8)),
        "other_count": int(uniq.sum()),
        "other_idf": b64(q[uniq]),
        "other_idf_lo": QUANT_LO,
        "other_idf_step": QUANT_STEP,
    }


def common_words(texts, min_songs=5):
    """Words in at least min_songs songs. Unlike the TF-IDF vocabulary, this keeps the very common
    words ("the", "you", "love") that max_df drops."""
    from collections import Counter
    df = Counter()
    for t in texts:
        df.update(set(t.split()))
    return [w for w, c in df.items() if c >= min_songs]


def add_word_lists(payload, words, stop, is_english):
    payload["stop"] = stop
    # english_share needs the notebook's English test. Shipping it for words in 5+ songs is enough:
    # rarer words are almost all names, slang spellings or other languages
    payload["english"] = sorted(w for w in words if is_english(w))
    return payload


class Exported:
    """Python mirror of predict.js, decoding the same payload. Used to measure the export's accuracy."""

    def __init__(self, p):
        self.classes = np.array(p["classes"])
        self.terms = {t: i for i, t in enumerate(p["terms"])}
        self.idf = np.frombuffer(base64.b64decode(p["idf"]), dtype=np.float32).astype(np.float64)
        C = len(self.classes)
        self.coef = np.frombuffer(base64.b64decode(p["coef"]), dtype=np.int16).reshape(-1, C) * p["coef_scale"]
        raw = np.frombuffer(base64.b64decode(p["other_hashes"]), dtype=np.uint8)
        hashes, cur, shift, prev = [], 0, 0, 0
        for b in raw.tolist():
            cur |= (b & 0x7F) << shift
            if b & 0x80:
                shift += 7
            else:
                prev += cur
                hashes.append(prev)
                cur = shift = 0
        q = np.frombuffer(base64.b64decode(p["other_idf"]), dtype=np.uint8)
        self.other = dict(zip(hashes, p["other_idf_lo"] + q * p["other_idf_step"]))
        self.p = p
        self.stop = set(p["stop"])
        self.english = set(p["english"])

    def stats(self, text):
        """The 8 statistics from cleaned text with line breaks (as the cleaning step computes them)."""
        from collections import Counter
        lines = [" ".join(l.split()) for l in text.split("\n")]
        lines = [l for l in lines if l]
        toks = " ".join(lines).split()
        n = len(toks)
        if n == 0:
            return None, ""
        counts = Counter(lines)
        return [n, len(lines), n / len(lines), len(set(toks)) / n,
                sum(c for c in counts.values() if c > 1) / len(lines), sum(map(len, toks)) / n,
                sum(w in self.stop for w in toks) / n, sum(w in self.english for w in toks) / n], " ".join(toks)

    def logits(self, flat, stats):
        toks = flat.split()
        grams = {}
        for g in toks + [a + " " + b for a, b in zip(toks, toks[1:])]:
            grams[g] = grams.get(g, 0) + 1
        norm2, kept = 0.0, []
        for g, c in grams.items():
            tf = 1 + np.log(c)
            i = self.terms.get(g)
            if i is not None:
                v = tf * self.idf[i]
                kept.append((i, v))
            else:
                idf = self.other.get(fnv1a(g))
                if idf is None:
                    continue
                v = tf * idf
            norm2 += v * v
        z = np.array(self.p["intercept"], dtype=np.float64)
        if norm2 > 0:
            norm = np.sqrt(norm2)
            for i, v in kept:
                z = z + (v / norm) * self.coef[i]
        s = np.array(stats, dtype=np.float64)
        s[:2] = np.log1p(s[:2])
        s = (s - self.p["stat_mean"]) / self.p["stat_scale"]
        return z + s @ np.array(self.p["stat_coef"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="model.json")
    ap.add_argument("--max-terms", type=int, default=60_000, help="n-grams that keep their weights")
    ap.add_argument("--check-songs", type=int, default=20_000, help="test-set songs for the pruning check (0 to skip)")
    args = ap.parse_args()

    stat_cols = json.load(open("data/v2_stat_cols.json")) if Path("data/v2_stat_cols.json").exists() else [
        "n_words", "n_lines", "words_per_line", "type_token_ratio", "repeated_line_share",
        "mean_word_len", "stopword_share", "english_share"]
    info = json.load(open("model/v2_final_model.json"))
    assert info["model"] == "Logistic regression", "the site runs a logistic regression"
    vec = joblib.load("model/v2_final_word_tfidf.joblib")
    clf = joblib.load("model/v2_final_logistic_regression.joblib")
    scaler = joblib.load("model/v2_final_stats_scaler.joblib")
    stop, is_english = english_words()
    import pandas as pd
    df = pd.read_parquet("data/v2_final.parquet", columns=["lyrics_clean", "genre", "split"] + stat_cols)
    words_all = common_words(df["lyrics_clean"])

    payload = add_word_lists(build(vec, clf, scaler, stat_cols, info["n_songs"], args.max_terms), words_all, stop, is_english)
    payload["test_scores"] = info["test_scores"]
    out = Path(args.out)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"{len(vec.vocabulary_):,} n-grams in the vocabulary, {len(payload['terms']):,} keep their weights, "
          f"{payload['other_count']:,} hashed for the norm, {len(payload['english']):,} English words")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if args.check_songs:
        from sklearn.metrics import f1_score
        import scipy.sparse as sp

        vec_tr = joblib.load("model/v2_word_tfidf.joblib")
        clf_tr = joblib.load("model/v2_logistic_regression.joblib")
        sc_tr = joblib.load("model/v2_stats_scaler.joblib")
        n_train = int((df["split"] == "train").sum())
        test = df[df["split"] == "test"].sample(min(args.check_songs, (df["split"] == "test").sum()), random_state=0)
        exp = Exported(add_word_lists(build(vec_tr, clf_tr, sc_tr, stat_cols, n_train, args.max_terms),
                                      common_words(df.loc[df["split"] == "train", "lyrics_clean"]), stop, is_english))

        S = np.array(test[stat_cols], dtype=np.float64)
        S[:, :2] = np.log1p(S[:, :2])
        X = sp.hstack([vec_tr.transform(test["lyrics_clean"]), sp.csr_matrix(sc_tr.transform(S))]).tocsr()
        full = clf_tr.predict(X)
        # english_share recomputed from the shipped word list, as the browser will
        rows = test[stat_cols].to_numpy(dtype=np.float64).copy()
        eng_i = stat_cols.index("english_share")
        for r, t in zip(rows, test["lyrics_clean"]):
            toks = t.split()
            r[eng_i] = sum(w in exp.english for w in toks) / len(toks)
        pred = exp.classes[[exp.logits(t, r).argmax() for t, r in zip(test["lyrics_clean"], rows)]]
        y = test["genre"].to_numpy()
        print(f"pruning check on {len(test):,} held-out songs (train-only model): "
              f"accuracy {np.mean(full == y):.4f} -> {np.mean(pred == y):.4f}, "
              f"macro-F1 {f1_score(y, full, average='macro'):.4f} -> {f1_score(y, pred, average='macro'):.4f}, "
              f"same prediction {np.mean(pred == full):.1%}")


if __name__ == "__main__":
    main()
