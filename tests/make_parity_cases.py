#!/usr/bin/env python3
"""Write data/parity_cases.json: raw lyrics plus the Python predictions predict.js must reproduce.

    python tests/make_parity_cases.py && node tests/parity.js

The cleaning code is taken from genre-prediction-v2.ipynb itself, so the test follows the notebook.
The cases contain lyrics, so they go to data/ (not committed).
"""
import json
import os
import re  # noqa: F401  (used by the notebook cell run below)
import sys
import unicodedata  # noqa: F401
from collections import Counter  # noqa: F401
from functools import lru_cache  # noqa: F401

import joblib
import kagglehub
import nbformat
import nltk  # noqa: F401
import numpy as np
import pandas as pd
import scipy.sparse as sp
from nltk.corpus import stopwords, words, wordnet  # noqa: F401
from nltk.stem import WordNetLemmatizer  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import export_model as em  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000

nb = nbformat.read("genre-prediction-v2.ipynb", as_version=4)
cell = next(c.source for c in nb.cells if c.cell_type == "code" and "def clean_song" in c.source)
exec(cell.split("\nt0 = time.time()")[0], globals())  # regexes, word lists and clean_song

final = pd.read_parquet("data/v2_final.parquet", columns=["id", "lyrics_clean", "genre", "split"])
sample = final.sample(N, random_state=1)
raw = pd.read_csv(os.path.join(kagglehub.dataset_download("serkantysz/550k-spotify-songs-audio-lyrics-and-genres"),
                               "songs.csv"), usecols=["id", "lyrics"])
raw = raw.drop_duplicates("id").set_index("id").loc[sample["id"], "lyrics"]

payload = json.load(open("model.json"))
mirror = em.Exported(payload)
vec = joblib.load("model/v2_final_word_tfidf.joblib")
clf = joblib.load("model/v2_final_logistic_regression.joblib")
sc = joblib.load("model/v2_final_stats_scaler.joblib")

cases, same_clean = [], 0
for (song_id, stored), text in zip(sample[["id", "lyrics_clean"]].itertuples(index=False), raw):
    flat, st = clean_song(text)
    same_clean += flat == stored
    vals = [st[c] for c in payload["stat_cols"]]
    s = np.array(vals, dtype=np.float64)
    s[:2] = np.log1p(s[:2])
    x = sp.hstack([vec.transform([flat]), sp.csr_matrix(sc.transform(s[None]))]).tocsr()
    # The mirror's english_share uses the shipped word list, as the browser does
    toks = flat.split()
    vals_m = list(vals)
    vals_m[payload["stat_cols"].index("english_share")] = sum(w in mirror.english for w in toks) / len(toks)
    cases.append({"id": song_id, "lyrics": text, "clean": flat, "stats": vals, "stats_site": vals_m,
                  "logits_full": clf.decision_function(x)[0].round(6).tolist(),
                  "logits_export": mirror.logits(flat, vals_m).round(6).tolist()})

print(f"notebook cleaning reproduces the stored lyrics_clean for {same_clean}/{N} songs")
json.dump({"classes": payload["classes"], "cases": cases}, open("data/parity_cases.json", "w"))
print(f"wrote data/parity_cases.json ({N} songs)")
