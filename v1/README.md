# Spotify Genre Prediction from Lyrics: version 1

> **This is the record of the original project.** The current version is described in the [main README](../README.md). File paths below are relative to this `v1/` folder unless they start with `../`. The website now runs the version 2 model; this version's export is in git history.

Predicting a song's broad Spotify genre (Rock, Pop, Hip-Hop, …) from its lyrics alone, using classical NLP: regex cleaning, near-duplicate removal, TF-IDF features, and two linear classifiers. The trained model is also exported to a static web app that runs entirely in the browser.

**Live demo:** https://tylerhoong-rgb.github.io/Spotify-Genre-Prediction/ (search a song title and artist, or paste lyrics)

**Data:** [550K+ Spotify Songs: Audio, Lyrics & Genres](https://www.kaggle.com/datasets/serkantysz/550k-spotify-songs-audio-lyrics-and-genres) (Kaggle)

---

## Contents

| Path | What it is |
|---|---|
| `genre-prediction.ipynb` | Full pipeline: download, cleaning, deduplication, features, training, evaluation, analysis |
| `model/` | Trained artifacts: `tfidf_vectorizer.joblib`, `complement_nb.joblib`, `logistic_regression.joblib` |
| `export_model.py`* | Converts the vectorizer and logistic regression into `model.json` for the browser |
| `predict.js`* | JavaScript port of the cleaning, TF-IDF and logistic regression inference |
| `index.html`*, `model.json`* | The web app (search by song or paste lyrics), served by GitHub Pages from the repo root |
| `figures/` | Plots produced by the notebook's analysis section |
| `../requirements.txt` | Pinned package versions |

\* These lived at the repo root and now hold version 2. The version 1 files are in git history: `git show d85e7ba:export_model.py` (likewise `predict.js`, `index.html`, `model.json`).

Intermediate data (`data/*.csv`, `data/*.npz`) is produced by the notebook and is git-ignored because of its size.

---

## Dataset

- **550,622 songs**, 24 columns (audio features, lyrics, year, popularity, artist info, `genre`, `niche_genres`).
- Only `name`, `artists`, `lyrics` and `genre` are used.
- 10 target genres, heavily imbalanced:

| Genre | Songs (raw) | Share |
|---|---:|---:|
| Rock | 197,168 | 35.8% |
| Pop | 72,539 | 13.2% |
| Electronic | 69,755 | 12.7% |
| Folk | 50,843 | 9.2% |
| Country | 46,076 | 8.4% |
| Hip-Hop | 41,745 | 7.6% |
| R&B | 27,337 | 5.0% |
| Jazz | 17,010 | 3.1% |
| Blues | 15,976 | 2.9% |
| Classical | 12,173 | 2.2% |

---

## Pipeline

### 1. Text cleaning (regex)

Applied in this order (order matters, e.g. singer labels are detected by capitalization so they are stripped before lowercasing):

1. Convert literal `\n`, `\r`, `\"` escape sequences into real characters.
2. Remove singer labels at the start of a line (`PHANTOM:`, `Madame Giry:`).
3. Lowercase.
4. Remove bracketed tags (`[Chorus]`, `[Verse 2: Artist]`, `[?]`).
5. Remove bare section lines (`Chorus`, `Bridge 2x`, `Instrumental`, `Solo`, …).
6. Collapse line breaks into spaces.
7. Normalize curly apostrophes and strip accents (NFKD), so `café` → `cafe`.
8. Replace everything that is not `a–z` with a space.

60 songs with no Latin letters left (instrumentals, non-Latin scripts) were dropped → **550,562 songs**.

### 2. Near-duplicate removal (two-stage hybrid filter)

The dataset contains many repeated versions of the same song (remasters, live versions, deluxe editions). Leaving them in inflates scores, because the same lyrics would appear in training and test.

- Songs are grouped by **primary artist** and sorted by title length, so the shortest title (usually the original, e.g. `Song` before `Song - Remastered 2011`) is the one kept.
- **Stage 1, fast prefilter:** within each artist, compute the **Jaccard similarity** of word sets for every pair using sparse matrix products (in blocks of 1,000 rows to keep memory flat). Only pairs with Jaccard ≥ 0.5 move on.
- **Stage 2, exact comparison:** for surviving pairs, compute `difflib.SequenceMatcher` similarity on the word sequences, keeping each song's best match among earlier songs.
- Songs whose best score is **≥ 0.90** are dropped. Scores are stored, so the threshold can be changed without recomputing.

This compared songs across 28,257 multi-song artists and removed **114,789 near-duplicates (~21%)** → **435,773 songs**.

### 3. Stop words and lemmatization

- NLTK English stop words removed, along with tokens shorter than 2 characters.
- WordNet lemmatization without POS tagging: verb first, then noun (`running` → `run`, `hearts` → `heart`), cached per word for speed.
- 20 songs made only of stop words were dropped → **435,753 songs** in the final dataset.

### 4. Train/test split by artist

`StratifiedGroupKFold` (5 folds, first fold used as the test set):

- **Stratified** by genre, so each split keeps the same genre proportions.
- **Grouped** by primary artist, so **no artist appears in both train and test**. This stops the model from scoring well by memorizing an artist's vocabulary instead of learning genre.

Result: **348,602 train / 87,151 test**, 0 artists shared.

### 5. TF-IDF features

Unigram `TfidfVectorizer` with:

- `min_df=5`: ignore words in fewer than 5 songs
- `max_df=0.5`: ignore words in more than half of all songs
- `sublinear_tf=True`: use `1 + log(tf)`, so a chorus repeated 20 times does not count 20×
- L2 row normalization

Final vocabulary: **47,057 terms**, about 60 non-zero terms per song (99.87% sparse).

### 6. Models

| Model | Setup |
|---|---|
| **Complement Naive Bayes** (baseline) | Default settings. Complement NB is designed for imbalanced text classification. |
| **Logistic Regression** | Multinomial, `class_weight="balanced"`, `lbfgs`. `C` tuned over {1, 4, 16, 64} with 5-fold `StratifiedGroupKFold` CV (stratified by genre, grouped by artist) on a 100k-song subsample, scoring macro-F1. Best `C = 1`; refit on the full training set. |

---

## Results (held-out test set, 87,151 songs, unseen artists)

| Model | Accuracy | Macro ROC-AUC (OvR) | Macro F1 | Macro sensitivity | Macro specificity |
|---|---:|---:|---:|---:|---:|
| Complement NB | 0.474 | 0.813 | 0.337 | 0.342 | 0.933 |
| **Logistic Regression** | **0.475** | **0.843** | **0.424** | **0.490** | **0.941** |

For reference, always predicting Rock would score 36.4% accuracy.

Accuracy is nearly identical, but the two models behave very differently. Naive Bayes leans on the large classes (Rock recall 0.71, Blues recall 0.07). The class-balanced logistic regression spreads its predictions across genres, which raises macro-F1 by about 9 points and lifts minority-genre recall several-fold.

### Per-genre (Logistic Regression)

| Genre | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Hip-Hop | 0.758 | 0.792 | 0.775 | 0.962 |
| Rock | 0.779 | 0.495 | 0.605 | 0.828 |
| Country | 0.467 | 0.529 | 0.496 | 0.876 |
| Electronic | 0.401 | 0.488 | 0.440 | 0.802 |
| R&B | 0.336 | 0.505 | 0.404 | 0.873 |
| Folk | 0.402 | 0.389 | 0.396 | 0.792 |
| Jazz | 0.274 | 0.567 | 0.369 | 0.885 |
| Blues | 0.208 | 0.510 | 0.295 | 0.869 |
| Pop | 0.306 | 0.201 | 0.243 | 0.718 |
| Classical | 0.147 | 0.419 | 0.218 | 0.825 |

**Takeaways**

- **Hip-Hop** is by far the easiest genre: it has a distinctive vocabulary.
- **Pop** is the hardest (ROC-AUC 0.72). Its lyrics overlap heavily with every other genre, so "pop" is more a production and marketing label than a lyrical one.
- **Classical and Blues** have low precision. Balanced class weights make the model predict them more often, and many of those guesses are wrong.
- Lyrics alone carry real but limited genre signal. A macro ROC-AUC of 0.84 means the model ranks genres well even when its top-1 guess is wrong.

---

## Analysis

The last section of the notebook loads the saved model and test set and digs into what the model learned.

### Where the errors go

![Row-normalized confusion matrix](figures/confusion_matrix.png)

Each row is a true genre, and the diagonal is recall.

- **Pop is spread across everything.** Only 20% of Pop songs are labeled Pop; 17% go to Electronic and 11% to R&B.
- **Rock and Electronic swap the most.** 13% of Rock is predicted Electronic and 12% of Electronic is predicted Rock.
- **The confusions follow related genres:** Country ↔ Blues (10% / 12%), Jazz ↔ Classical (9% / 12%), Hip-Hop ↔ R&B (8% each).

### What the model learned

![Top words per genre](figures/top_words.png)

Many of the top words are real genre markers (Country: *truck*, *porch*, *whiskey*; Electronic: *rave*, *bass*, *dj*; Rock: *scream*, *metal*, *punk*). The rest point to quirks in the labels:

- **Folk's strongest words are reggae terms** (*jah*, *reggae*, *ska*, *inna*). Reggae artists appear to be filed under Folk in this dataset.
- **Classical's strongest words are characters from musicals** (*Cosette*, *Valjean*, *Christine*, *Broadway*). Cast recordings are filed under Classical, which fits Classical's low precision.
- **Country's top word is "instrumental".** Some songs whose lyrics are only an "instrumental" placeholder get through the cleaning step, and they cluster in one genre.
- **Pop has no clear vocabulary.** Its top terms are a mix of proper nouns and filler (*ayy*, *Pokémon*, *film*), which matches its weak recall.

### Genre is an artist-level label

Joining each song to its first artist in the dataset's `artists.csv` shows that **98.0% of songs carry exactly their artist's `main_genre`**. In the cleaned data, 87.7% of artists with 2+ songs have every song in a single genre (grouped by artist name, so artists who share a name are merged).

So the target is really "what genre is this artist", not "what genre is this song". A slow ballad by a metal band is labeled Rock. This puts a ceiling on any lyrics-only model, and it explains why the split by artist matters so much.

### The website's model is as accurate as the full one

`export_model.py` keeps coefficients for only 40,000 of the 47,057 terms and rounds them to 4 decimals. Scored on the test set, the exported `model.json` gets **0.4745 accuracy vs 0.4747** for the full model, and agrees with it on **99.93%** of songs.

---

## Web app

The site reproduces the notebook's inference in plain JavaScript, with no server:

1. `export_model.py` writes `model.json` with the vocabulary, IDF weights, intercepts, and coefficients for the 40,000 strongest terms (rounded to 4 decimals). It also writes the stop-word list and a precomputed **lemma map** generated with the real NLTK lemmatizer, so the browser tokenizes the same way training did. Pruning costs 0.02 points of accuracy (see [Analysis](#the-websites-model-is-as-accurate-as-the-full-one)).
2. `predict.js` ports the cleaning regexes, sublinear TF-IDF with L2 normalization, and softmax.
3. `index.html` looks up lyrics from [LRCLIB](https://lrclib.net) by song title and artist, or accepts pasted lyrics. It shows the top-3 genres and the words pushing the prediction toward the top genre. Lyrics are processed on the device and are not stored.

---

## Reproducing

```bash
# from the repo root
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
python -m ipykernel install --user --name spotify-genre   # so the notebook runs in this venv
jupyter notebook v1/genre-prediction.ipynb  # pick the spotify-genre kernel, run all cells (dedup takes a while)
git show d85e7ba:export_model.py > export_v1.py
python export_v1.py --models v1/model --data v1/data --out model_v1.json   # version 1's export
# The site at the repo root now runs version 2; version 1's site is in git history at d85e7ba.
```

Developed with Python 3.14. Kaggle API credentials are needed for `kagglehub` to download the data. The analysis section at the end of the notebook only needs `model/` and `data/`, so it can be re-run on its own.

---

## Limitations and future work

- **Artist-level labels.** 98% of songs inherit their artist's genre (see [Analysis](#genre-is-an-artist-level-label)). Predicting at the artist level (pooling all of an artist's lyrics) may be a more honest framing, or song-level labels could come from another source.
- **Label quirks.** Reggae sits under Folk and musical-theatre cast recordings under Classical. Relabeling or removing them would make those classes cleaner.
- **Cleaning.** Lyrics that are only an "instrumental" placeholder should be dropped, as should others like "lyrics not available".
- **Covers.** A cover is the same lyrics sung by another artist, often in a different style and sometimes a different genre. Duplicate detection only compares songs within one artist, so covers stay in the data with conflicting labels. Extending the similarity check across artists would remove them, but that only hides the problem rather than solving it. Telling a cover's genre apart needs features beyond the words, such as prosody or the audio features, which a lyrics-only model doesn't see.
- **Multi-label sub-genres.** `niche_genres` is a list per song, so it suits multi-label classification (one-vs-rest or classifier chains).
- **Deduplication.** The 0.90 threshold is arbitrary. It could be tuned by hand-labeling a sample of pairs. Duplicates are only searched within the same primary artist, so covers and features by other artists remain. Alternatives include title normalization (stripping "Remastered", "Live", "feat."), MinHash/LSH across the whole corpus, or clustering.
- **Tuning.** The best `C` (1) sits at the edge of the grid, so smaller values should be tried. `lbfgs` hit its 300-iteration limit (convergence warnings), so a higher `max_iter` or the `saga` solver is worth testing. Tuning used a 100k subsample.
- **Features.** Bigrams, character n-grams, or keeping filler words (`yeah`, `oh`, `na`) might help genres such as Pop and R&B. Combining lyrics with the dataset's audio features (danceability, energy, acousticness, …) would likely give the biggest improvement.
- **Models.** Linear SVMs and gradient boosting are cheap next steps. MLPs, LSTMs, or fine-tuned transformer embeddings (e.g. sentence-transformers or DistilBERT) are known to work well for text classification but need more compute than was available.
