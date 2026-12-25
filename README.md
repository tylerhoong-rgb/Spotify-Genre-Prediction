# Spotify Genre Prediction from Lyrics

Predicting a song's broad Spotify genre (Rock, Pop, Hip-Hop and 7 others) from its lyrics, with classical NLP and machine learning: regex cleaning, near-duplicate removal, TF-IDF n-grams, and linear models compared against XGBoost. The best model runs in the browser on a static website.

This is **version 2** of the project that implements some fixes and features I wanted to add after working on Version 1. [Version 1](v1/README.md) is kept as a record in `v1/`.

**Live demo:** https://tylerhoong-rgb.github.io/Spotify-Genre-Prediction/ (search a song title and artist, or paste lyrics)

**Data:** [550K+ Spotify Songs: Audio, Lyrics & Genres](https://www.kaggle.com/datasets/serkantysz/550k-spotify-songs-audio-lyrics-and-genres) (Kaggle)

---

## Results

All models are scored once on a held-out test set of **75,396 songs by artists, split before training**. The main metric is **macro-F1** (the mean F1 across the 10 genres), because the genres are very imbalanced: always guessing Rock would score 38.7% accuracy.

| Model | Inputs | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Version 1 recipe (LR on lemmatized unigrams) | lyrics | 0.482 | 0.466 | 0.403 | 0.840 |
| Complement Naive Bayes | lyrics | 0.510 | 0.341 | 0.335 | 0.818 |
| **Logistic regression** (on the website) | lyrics | 0.537 | 0.480 | **0.453** | 0.856 |
| Linear SVM | lyrics | **0.554** | 0.478 | 0.449 | 0.845 |
| XGBoost on 5,000 n-grams | lyrics | 0.479 | 0.462 | 0.399 | 0.835 |
| Stacked XGBoost (SVM + NB scores + statistics) | lyrics | 0.524 | **0.513** | 0.444 | **0.864** |
| XGBoost on audio features only | audio | 0.511 | 0.450 | 0.380 | 0.854 |
| Stacked XGBoost + audio features | lyrics + audio | 0.612 | 0.588 | 0.517 | 0.911 |

![Macro-F1 of every model](figures/model_comparison.png)

- **Version 2's logistic regression beats version 1's recipe by 5 points of macro-F1** on the same test set (0.453 against 0.403). Most of the gain comes from the features, not the model.
- **The linear SVM ties** logistic regression (higher accuracy, lower macro-F1 and ROC-AUC). **Stacked XGBoost** ranks genres best (ROC-AUC 0.864, balanced accuracy 0.513) but doesn't pick the single top genre better. XGBoost on n-grams is the weakest new model: it only sees the 5,000 n-grams it can afford, where the linear models use all 750k.
- **Audio and lyrics carry different information.** Spotify's audio features alone (danceability, energy, acousticness…) score below lyrics alone, but adding them to the lyrics stack lifts macro-F1 from 0.444 to **0.517**. The website can't use them (see [The website](#the-website)) because spotify's audio features aren't available anymore.

Version 1 reported 0.475 accuracy and 0.424 macro-F1 on its own test set. That number isn't comparable because its test set still contained covers and re-releases of training songs, which version 2's deduplication removes.

### Per genre (logistic regression)

| Genre | F1, version 1 recipe | F1, version 2 | Change | ROC-AUC |
|---|---:|---:|---:|---:|
| Hip-Hop | 0.785 | 0.795 | +0.010 | 0.966 |
| Rock | 0.642 | 0.686 | +0.044 | 0.861 |
| Country | 0.510 | 0.558 | +0.048 | 0.905 |
| R&B | 0.419 | 0.465 | +0.046 | 0.909 |
| Electronic | 0.424 | 0.448 | +0.024 | 0.820 |
| Blues | 0.317 | 0.405 | +0.088 | 0.908 |
| Folk | 0.343 | 0.384 | +0.041 | 0.805 |
| Pop | 0.254 | 0.292 | +0.039 | 0.734 |
| Classical | 0.172 | 0.261 | +0.089 | 0.826 |
| Jazz | 0.164 | 0.233 | +0.069 | 0.831 |

The smallest genres gained the most. Pop is still the hardest: its lyrics overlap with every other genre.

![Confusion matrix of the logistic regression](figures/confusion_matrix_v2.png)

---

## What changed from version 1

| | Version 1 | Version 2 |
|---|---|---|
| Cleaning | brackets, section lines, accents | also credit lines, stage directions, "instrumental", contractions kept whole (`don't` → `dont`) |
| Filtering | songs with no letters | also non-English lyrics and lyrics under 20 words |
| Deduplication | near-duplicates within one artist | near-duplicates across **all** artists (MinHash LSH) plus normalized titles |
| Songs used | 435,773 | 376,980 |
| Features | lemmatized unigrams, stop words removed | all words, 1–2-grams, plus 8 lyric-structure statistics |
| Tuning | logistic regression `C` only, best value at the edge of the grid | every model, grids on both sides of the best value, grouped by artist |
| Models | Naive Bayes, logistic regression | also linear SVM, XGBoost, stacking, and an audio-feature experiment |

---

## Pipeline

All of it is in [`genre-prediction-v2.ipynb`](genre-prediction-v2.ipynb). Each section saves its output to `data/`, so a section can be re-run on its own.

### 1. Cleaning and filtering

`clean_song` applies, in order:
1. Turn literal escape sequences into real characters.
2. Remove singer labels (`PHANTOM:`) and credit lines (`Written by: …`).
3. Lowercase.
4. Remove bracketed tags (`[Chorus]`), bare section lines (`Bridge 2x`), stage directions (`(repeat x2)`) and the word "instrumental", which was version 1's strongest Country word because of placeholder lyrics.
5. Join contractions (`don't` → `dont`), fold accents, and replace everything except letters and line breaks with spaces.

Before the line breaks are dropped, it records **8 lyric statistics**: word count, line count, words per line, type-token ratio, share of repeated lines, mean word length, stop-word share and English-word share.

From the 550,622 songs, it then drops:
- 60 with no letters left
- 899 non-English, where under 60% of words are in NLTK's English word lists
- 1,451 under 20 words

That leaves 548,212. A stop-word ratio turned out to be a poor language filter, since it flags patois and terse metal lyrics. The English-vocabulary share separates them cleanly: 99% of songs score at least 0.81.

### 2. Deduplication

Version 1 only compared songs by the same artist. The dataset also has covers, compilations and re-releases under other artists, which can put the same lyrics in both training and test.

- **Lyrics rule:** a MinHash LSH index on 3-word shingles (128 permutations) finds candidate pairs across all 548k songs. Pairs with an exact shingle Jaccard of at least 0.30 count as the same song. Spot checks showed that even pairs at 0.2–0.4 are mostly the same song (covers, carols, edits).
- **Title rule:** two songs by the same artist whose normalized titles match (dropping "- Remastered 2011", parentheses and "feat.") count as the same song when their word-set Jaccard is at least 0.30.
- The two rules are merged with union-find, and each cluster keeps its **most popular** version.

This found 78,828 clusters with more than one version, the largest being 352 versions of "Let It Snow". It removed **171,218 songs (31%)**, about 56k more than version 1. Jazz lost 63% of its songs, mostly standards recorded by many artists, while Hip-Hop lost 21%. Another 14 songs had no content words left and were dropped, leaving **376,980**.

### 3. Split

`StratifiedGroupKFold` grouped by primary artist ID: **301,584 training** and **75,396 test** songs, with no artist on both sides. Every cross-validation inside training is grouped by artist the same way.

### 4. Features

Five feature sets were compared with a linear SVM on a 100k-song subsample (macro-F1 at the best `C`):

| Set | Features | Count | Macro-F1 |
|---|---|---:|---:|
| A | lemmatized unigrams, stop words removed (version 1) | 23,159 | 0.382 |
| B | lemmatized 1–2-grams | 202,407 | 0.395 |
| C | all words, 1–2-grams | 264,232 | 0.415 |
| D | C plus character 2–5-grams | 368,287 | 0.420 |
| E | D plus the 8 statistics | 368,295 | 0.427 |

Keeping stop words and adding bigrams gave the biggest jump (+3.3 points over A): phrases like "be mine" or "night baby" carry genre. Character n-grams added 0.6 points but made every fit several times slower, and the SVM at `C = 1` didn't finish in 30 minutes. So the final features are **set C plus the statistics**: 751,842 TF-IDF 1–2-grams (`min_df=5`, `max_df=0.5`, sublinear tf) and the 8 statistics, standardized.

### 5. Models and tuning

Linear models were tuned with 5-fold grouped cross-validation on a 100k subsample, scored by macro-F1, then refit on the full training set.

| Model | Grid | Best | CV macro-F1 |
|---|---|---|---:|
| Complement NB (text only) | `alpha` ∈ {0.03, 0.1, 0.3, 1} | 0.1 | 0.313 |
| Logistic regression (`balanced`, `max_iter=2000`) | `C` ∈ {0.3, 1, 3, 10} | 3 | 0.432 |
| Linear SVM (`balanced`) | `C` ∈ {0.03, 0.1, 0.3, 1} | 0.3 | 0.423 |

**XGBoost** (`hist`, balanced sample weights) chose its depth from {4, 6, 8} and its number of trees by early stopping on a grouped 20% of the training set:
- **On text:** the 5,000 n-grams with the highest chi² score, plus the statistics.
- **Stacked:** 5-fold out-of-fold SVM decision scores and Naive Bayes log-probabilities, plus the statistics. The booster learns how to combine the linear models and when to trust each one. The SVM scores carry 65% of its gain.
- **With audio:** the same stack plus Spotify's 12 audio features, and a separate model on audio alone.

### 6. Final model

The test set chose the model; then **logistic regression was refit on all 376,980 songs** (train + test) with `C = 3`. Its vocabulary and scaler were refit too, so words that only occur in test-set songs are included. This refit is what the website runs. It has no held-out score of its own; expect the test score above.

---

## The website

`index.html`, `predict.js` and `model.json` are served by GitHub Pages from the repo root. Everything runs on the visitor's device.

1. **Lyrics** come from [LRCLIB](https://lrclib.net), a free lyrics API that needs no key and allows browser requests. If a search with version tags ("- 2011 Remaster", "(Live)", "feat.") finds nothing, the site retries without them. Visitors can also paste lyrics.
2. **`predict.js`** ports the notebook's cleaning, the 8 statistics, 1–2-gram TF-IDF and the logistic regression. It also shows the words and phrases that pushed the prediction toward the top genre.
3. **`model.json`** (6.4 MB, 4 MB compressed) is written by `export_model.py`:
   - The full model has 885k n-grams, so the export keeps weights for the **60,000** that contribute most: their weight spread across genres × idf × how many songs use them.
   - TF-IDF normalization still needs every n-gram of a song, so the other 825k are shipped as sorted 32-bit hashes with a 1-byte idf each. That's enough to compute the norm, but not to recover the words.
   - Weights are centred per n-gram and stored as 16-bit integers.

**How much does the export lose?** `export_model.py` builds the same export from the train-only model and scores it on 20,000 held-out songs: accuracy goes from 0.538 to 0.537 and macro-F1 from 0.456 to 0.453.

**Is the JavaScript the same as Python?** `tests/` checks it against the notebook on 3,000 raw lyrics. The cleaned text and statistics are identical, and the predicted genre matches the Python export on all 3,000 songs (logits within 1e-6).

**Why no audio features on the site?** No lyrics service provides them. They came from Spotify's audio-features API, which closed to new apps in November 2024. The "+ audio" model only runs in the notebook, on the dataset's stored features.

---

## Which models are where

| Model | Where | How to get it |
|---|---|---|
| **Logistic regression refit on all songs** (the website's model) | `model.json`, in this repo | Already here. `python export_model.py` rebuilds it from `model/v2_final_*` |
| Every other version 2 model | `model/` (git-ignored) | Run the notebook (below) |
| Version 1's models | `v1/model/`, in this repo | See [v1/README.md](v1/README.md) |

`model/` is not committed because the files are large: the Naive Bayes model alone is 126 MB, over GitHub's 100 MB limit, and the folder is ~365 MB. Running the notebook writes:

| File | What it is |
|---|---|
| `v2_final_word_tfidf.joblib`, `v2_final_stats_scaler.joblib`, `v2_final_logistic_regression.joblib` | The refit website model (all 376,980 songs) |
| `v2_word_tfidf.joblib`, `v2_stats_scaler.joblib` | Train-only feature pipeline for the models below |
| `v2_logistic_regression.joblib`, `v2_linear_svm.joblib`, `v2_complement_nb.joblib` | Train-only linear models (the ones scored above) |
| `v2_xgb_text.json` + `v2_xgb_text_selector.joblib` | XGBoost on the top 5,000 n-grams |
| `v2_xgb_stacked.json`, `v2_xgb_stacked_audio.json`, `v2_xgb_audio.json` | Stacked and audio XGBoost boosters |

### Using them on new lyrics

Run the notebook's setup and cleaning cells (sections 1–2) so that `clean_song` is defined, then:

```python
import json
import joblib
import numpy as np
import scipy.sparse as sp

STAT_COLS = json.load(open("data/v2_stat_cols.json"))
vec = joblib.load("model/v2_word_tfidf.joblib")            # or v2_final_word_tfidf.joblib
scaler = joblib.load("model/v2_stats_scaler.joblib")       # or v2_final_stats_scaler.joblib

flat, stats = clean_song(lyrics)                           # lyrics: the raw text of one song
raw_stats = np.array([[stats[c] for c in STAT_COLS]])
s = raw_stats.copy()
s[:, :2] = np.log1p(s[:, :2])                              # word and line counts are logged before scaling
X_text = vec.transform([flat])
X = sp.hstack([X_text, sp.csr_matrix(scaler.transform(s))]).tocsr()

lr = joblib.load("model/v2_logistic_regression.joblib")    # or v2_final_logistic_regression.joblib with the v2_final_ pipeline
svm = joblib.load("model/v2_linear_svm.joblib")
nb = joblib.load("model/v2_complement_nb.joblib")
print(dict(zip(lr.classes_, lr.predict_proba(X)[0].round(3))))
print(svm.predict(X)[0], nb.predict(X_text)[0])            # Naive Bayes takes the text features only

# Stacked XGBoost: SVM scores, NB log-probabilities and the unscaled statistics, in that order
import xgboost as xgb
booster = xgb.Booster(model_file="model/v2_xgb_stacked.json")
F = np.hstack([svm.decision_function(X), nb.predict_log_proba(X_text), raw_stats]).astype(np.float32)
print(lr.classes_[booster.predict(xgb.DMatrix(F)).argmax()])
# v2_xgb_stacked_audio.json takes the same columns followed by the 12 audio features
# (danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness,
#  liveness, valence, tempo, duration_ms); v2_xgb_audio.json takes the 12 audio features alone.
```

The boosters number genres in alphabetical order, the same as `lr.classes_`.

---

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
python -m ipykernel install --user --name spotify-genre   # so the notebook runs in this venv
```

```bash
jupyter notebook genre-prediction-v2.ipynb   # pick the spotify-genre kernel and run all cells
```

```bash
python export_model.py                       # rebuild model.json from model/v2_final_*
```

```bash
python tests/make_parity_cases.py && node tests/parity.js   # check predict.js against Python
```

```bash
python -m http.server                        # then open http://localhost:8000
```

Kaggle API credentials are needed for `kagglehub` to download the data. The whole notebook takes about 4 hours on a 10-core laptop. Most of that is the linear-model grid searches (about 2 hours), the out-of-fold SVMs for stacking (about 30 minutes) and the final refit (about 45 minutes). `data/` and `model/` are git-ignored; the notebook recreates them.

## Repository layout

| Path | What it is |
|---|---|
| `genre-prediction-v2.ipynb` | Version 2 pipeline, with outputs |
| `index.html`, `predict.js`, `model.json` | The website (GitHub Pages, repo root) |
| `export_model.py` | Writes `model.json` from the refit model and checks what pruning costs |
| `tests/` | Parity test between `predict.js` and the notebook |
| `figures/` | Version 2 plots |
| `v1/` | Version 1: notebook, models, figures and its README |
| `requirements.txt` | Pinned package versions (Python 3.14) |

---

## Limitations and next steps

- **Lyrics only go so far.** Even the best lyrics-only model is right about half the time. Genre is mostly about sound, as the audio experiment shows, and the 10 labels are broad: Pop and Folk cover very different songs.
- **Leftover artifacts:** about 240 lyrics start with a "Miscellaneous" category heading from the lyrics site, and some top features are artists singing their own names or specific words ("reedukay", "pokemon"). The artist-grouped split keeps these from inflating the test scores, but cleaning them out would tidy the features.
- **Deduplication thresholds** (0.30) were set by inspecting samples, not tuned against labels.
- **Character n-grams** helped (+0.6 points) but were too slow at this scale with `LinearSVC`. An SGD-based model or hashing could make them affordable.
- **Not tried:** sentence embeddings or a fine-tuned transformer, which usually beat TF-IDF on text classification but need far more compute; and audio features computed from preview clips, which would let the site use sound.
