"""Shared data code for StereoQueerEval (SemEval 2027 Task 8).

Everything that used to be copy-pasted across notebooks lives here: paths, loading,
text cleaning, emoji handling, building the model input, the frozen train/validation
split, label encoding, and the official metric. Notebooks import it with:

    import sys; from pathlib import Path
    sys.path.insert(0, str(next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "sqe_common.py").exists())))
    import sqe_common as sqe

Change behaviour here once instead of in every notebook.
"""

import hashlib
import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

# ---------------------------------------------------------------------------
# Paths -- nothing to edit here; see "Data setup" in README.md
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("SQE_DATA_DIR", REPO_ROOT / "data" / "StereoQueerEval_training"))
SPLIT_DIR = REPO_ROOT / "splits"
MODELS_DIR = Path(os.environ.get("SQE_MODELS_DIR", REPO_ROOT / "models"))  # Colab: local disk, see notebook
MANIFEST_PATH = SPLIT_DIR / "en_it_nl_seed42_manifest.json"

DATA_FILES = {
    "EN": "StereoQueerEval_EN_training.tsv",
    "IT": "StereoQueerEval_IT_training.tsv",
    "NL": "StereoQueerEval_NL_training.tsv",
    "FA": "StereoQueerEval_FA_development.tsv",  # 100 rows, no training data -> evaluation only
}
TRAIN_LANGS = ["EN", "IT", "NL"]

# Reproducibility -- the frozen split was made with these
RANDOM_SEED = 42
VALIDATION_SIZE = 0.20

# ---------------------------------------------------------------------------
# Tasks -- labels are listed in the same order as the official scorers
# ---------------------------------------------------------------------------
TASKS = {
    "A": {"column": "stereotype", "labels": ["no", "yes"]},
    "B": {"column": "hate_speech", "labels": ["no", "yes_explicit", "yes_implicit"]},
}

TEXT_COLUMNS = ["yt_title", "yt_description", "yt_comment"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_data(langs=TRAIN_LANGS):
    """Load the given languages into one DataFrame with `language` and `row_key` columns."""
    frames = []
    for lang in langs:
        path = DATA_DIR / DATA_FILES[lang]
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Put the data in <repo>/data/StereoQueerEval_training "
                "or set SQE_DATA_DIR (see 'Data setup' in README.md)."
            )
        df = pd.read_csv(path, sep="\t")
        df["language"] = lang
        frames.append(df)
    df_all = pd.concat(frames, ignore_index=True)
    df_all["row_key"] = df_all["language"].astype(str) + ":" + df_all["StereoQueerEval_id"].astype(str)
    if df_all["row_key"].duplicated().any():
        raise ValueError("Duplicate language:ID keys detected")
    return df_all


def data_report(df):
    """Quick sanity checks: missing values, duplicates, and label counts per language."""
    rows = []
    for lang, d in df.groupby("language"):
        rows.append({
            "language": lang,
            "rows": len(d),
            "missing values": int(d[TEXT_COLUMNS + [t["column"] for t in TASKS.values()]].isna().sum().sum()),
            "duplicate IDs": int(d["StereoQueerEval_id"].duplicated().sum()),
            "duplicate comments": int(d["yt_comment"].duplicated().sum()),
        })
    return pd.DataFrame(rows).set_index("language")


# ---------------------------------------------------------------------------
# Text cleaning and model input
# ---------------------------------------------------------------------------
def preprocess_text(value):
    """Normalize whitespace while preserving hashtags, placeholders, emojis, punctuation, and slang."""
    if pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = text.replace(" ", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def enrich_emojis(text):
    """Keep each emoji and add its English name, e.g. '😂 (face with tears of joy)'."""
    import emoji  # only needed when emoji enrichment is switched on

    if pd.isna(text):
        return ""
    text = str(text)
    for match in reversed(emoji.emoji_list(text)):
        original = match["emoji"]
        description = emoji.demojize(original, language="en").strip(":").replace("_", " ")
        text = text[:match["match_start"]] + f"{original} ({description})" + text[match["match_end"]:]
    # Strip the colour/presentation variation selector AFTER enriching (so ZWJ sequences like the rainbow flag
    # are still recognised). XLM-R handles emojis better without it (see NotesForReport.md).
    return text.replace("\ufe0f", "")


def add_clean_columns(df, emoji_descriptions=False):
    """Add `<col>_clean` for title/description/comment (optionally with emoji descriptions)."""
    df = df.copy()
    for col in TEXT_COLUMNS:
        df[f"{col}_clean"] = df[col].apply(preprocess_text)
        if emoji_descriptions:
            df[f"{col}_clean"] = df[f"{col}_clean"].apply(enrich_emojis)
    return df


CONTEXTS = {
    "comment": ["comment"],
    "title_comment": ["title", "comment"],
    "description_comment": ["description", "comment"],
    "full": ["title", "description", "comment"],
}
_FIELD = {"title": ("Title", "yt_title_clean"),
          "description": ("Description", "yt_description_clean"),
          "comment": ("Comment", "yt_comment_clean")}


def build_text(df, context="full"):
    """Return the model input, e.g. 'Title: ... Description: ... Comment: ...' for context='full'."""
    if context not in CONTEXTS:
        raise ValueError(f"context must be one of {list(CONTEXTS)}")
    parts = [f"{_FIELD[f][0]}: " + df[_FIELD[f][1]] for f in CONTEXTS[context]]
    text = parts[0]
    for p in parts[1:]:
        text = text + " " + p
    return text


# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------
def make_split(df):
    """Recreate the original split: per language, grouped by video (title + description),
    picking the GroupShuffleSplit candidate whose validation size and stereotype rate are
    closest to the targets. Expects `*_clean` columns WITHOUT emoji descriptions.
    Returns (train_keys, validation_keys) as sets of row_keys."""
    df = df.sort_values(["language", "StereoQueerEval_id"]).reset_index(drop=True)
    train_keys, val_keys = set(), set()
    for lang, data in df.groupby("language"):
        data = data.sort_values("StereoQueerEval_id").reset_index(drop=True)
        group_ids = pd.factorize(pd.Series(list(zip(data["yt_title_clean"], data["yt_description_clean"]))))[0]
        original_yes = data["stereotype"].eq("yes").mean()
        best_score, best_split = float("inf"), None
        splitter = GroupShuffleSplit(n_splits=200, test_size=VALIDATION_SIZE, random_state=RANDOM_SEED)
        for train_idx, val_idx in splitter.split(data, groups=group_ids):
            val_data = data.iloc[val_idx]
            if data.iloc[train_idx]["stereotype"].nunique() < 2 or val_data["stereotype"].nunique() < 2:
                continue
            score = (abs(len(val_data) / len(data) - VALIDATION_SIZE)
                     + abs(val_data["stereotype"].eq("yes").mean() - original_yes))
            if score < best_score:
                best_score, best_split = score, (train_idx, val_idx)
        if best_split is None:
            raise ValueError(f"No valid split found for {lang}")
        train_keys |= set(data.iloc[best_split[0]]["row_key"])
        val_keys |= set(data.iloc[best_split[1]]["row_key"])
    return train_keys, val_keys


def load_frozen_split(df, manifest_path=MANIFEST_PATH):
    """Split `df` using the frozen manifest (shared by Subtask A and B).
    Refuses to continue if the manifest doesn't exactly cover the loaded rows."""
    saved = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    train_ids, val_ids = set(saved["train_ids"]), set(saved["validation_ids"])
    keys = set(df["row_key"])
    if train_ids & val_ids:
        raise ValueError("Manifest has rows in both train and validation")
    if keys != train_ids | val_ids:
        raise ValueError(
            f"Manifest doesn't match the loaded data ({len(keys ^ (train_ids | val_ids))} rows differ). "
            "Check you loaded EN/IT/NL only and have the same dataset version."
        )
    train_df = df[df["row_key"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["row_key"].isin(val_ids)].reset_index(drop=True)
    return train_df, val_df


def split_fingerprint(df):
    """SHA-256 of the sorted row keys -- compare with teammates to confirm identical splits."""
    return hashlib.sha256("\n".join(sorted(df["row_key"])).encode("utf-8")).hexdigest()


def video_overlap(train_df, val_df):
    """Number of (language, title, description) video groups that appear in both splits (should be 0)."""
    cols = ["language", "yt_title_clean", "yt_description_clean"]
    return len(set(map(tuple, train_df[cols].to_numpy())) & set(map(tuple, val_df[cols].to_numpy())))


def label_distribution(df, task):
    """Percentage of each label per language for a task."""
    return pd.crosstab(df["language"], df[TASKS[task]["column"]], normalize="index").mul(100).round(1)


# ---------------------------------------------------------------------------
# Labels and metrics
# ---------------------------------------------------------------------------
def encode_labels(series, task):
    """Map label strings to ids (in TASKS order). Raises on unexpected values."""
    label2id = {l: i for i, l in enumerate(TASKS[task]["labels"])}
    ids = series.astype(str).str.strip().str.lower().map(label2id)
    if ids.isna().any():
        raise ValueError(f"Unexpected {task} labels: {sorted(series[ids.isna()].unique())}")
    return ids.astype(int).to_numpy()


def official_macro_f1(y_true, y_pred, task):
    """Same as the official task_a/task_b evaluation scripts: macro-F1 over all task labels.
    Accepts label strings or ids."""
    labels = TASKS[task]["labels"]
    if len(y_true) and not isinstance(np.asarray(y_true).flat[0], str):
        labels = list(range(len(labels)))
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)


# ---------------------------------------------------------------------------
# Sentence-pair input: comment first, video context second
# ---------------------------------------------------------------------------
def build_pair(df, context="full"):
    """Return (text_a, text_b) for sentence-pair encoding: the COMMENT is segment A and the video context is
    segment B ('title', 'description', or 'title | description'). Tokenise with truncation="longest_first" so
    long descriptions are trimmed and the comment is not. text_b is None for context='comment'.
    (The single string from build_text puts the comment last, so long descriptions push it past max_length.)"""
    if context not in CONTEXTS:
        raise ValueError(f"context must be one of {list(CONTEXTS)}")
    cols = {"title": "yt_title_clean", "description": "yt_description_clean"}
    fields = [f for f in CONTEXTS[context] if f != "comment"]
    if not fields:
        return df["yt_comment_clean"], None
    text_b = df[cols[fields[0]]]
    for f in fields[1:]:
        text_b = text_b + " | " + df[cols[f]]
    return df["yt_comment_clean"], text_b


# ---------------------------------------------------------------------------
# Persian: the 100 development rows split into a dev half and a test half
# ---------------------------------------------------------------------------
FA_MANIFEST_PATH = SPLIT_DIR / "fa_dev_test_seed42_manifest.json"


def make_fa_split(df, test_size=0.5):
    """Split the Persian rows into (dev_keys, test_keys), grouped by video (title + description) so no video
    appears in both halves. Of 500 GroupShuffleSplit candidates (seed 42) it keeps the one whose test half is
    closest to `test_size` and whose stereotype / hate-speech label shares are closest to the full set.
    Expects `*_clean` columns WITHOUT emoji descriptions."""
    data = df[df["language"] == "FA"].sort_values("StereoQueerEval_id").reset_index(drop=True)
    group_ids = pd.factorize(pd.Series(list(zip(data["yt_title_clean"], data["yt_description_clean"]))))[0]
    all_yes = data["stereotype"].eq("yes").mean()
    all_hate = data["hate_speech"].value_counts(normalize=True)
    best_score, best_split = float("inf"), None
    splitter = GroupShuffleSplit(n_splits=500, test_size=test_size, random_state=RANDOM_SEED)
    for dev_idx, test_idx in splitter.split(data, groups=group_ids):
        dev, test = data.iloc[dev_idx], data.iloc[test_idx]
        if dev["stereotype"].nunique() < 2 or test["stereotype"].nunique() < 2:
            continue
        test_hate = test["hate_speech"].value_counts(normalize=True).reindex(all_hate.index).fillna(0)
        score = (abs(len(test) / len(data) - test_size)
                 + abs(test["stereotype"].eq("yes").mean() - all_yes)
                 + 0.5 * float((test_hate - all_hate).abs().sum()))
        if score < best_score:
            best_score, best_split = score, (dev_idx, test_idx)
    if best_split is None:
        raise ValueError("No valid Persian split found")
    return set(data.iloc[best_split[0]]["row_key"]), set(data.iloc[best_split[1]]["row_key"])


def freeze_fa_split(df, manifest_path=FA_MANIFEST_PATH):
    """Create the Persian manifest if it does not exist yet (it is committed in splits/; normally already there)."""
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        return manifest_path
    dev_keys, test_keys = make_fa_split(df)
    manifest_path.parent.mkdir(exist_ok=True)
    manifest_path.write_text(json.dumps({"seed": RANDOM_SEED, "dev_ids": sorted(dev_keys), "test_ids": sorted(test_keys)},
                                        indent=2), encoding="utf-8")
    return manifest_path


def load_fa_split(df, manifest_path=FA_MANIFEST_PATH):
    """Split the Persian rows of `df` into (fa_dev, fa_test) using the frozen manifest.
    Refuses to continue if the manifest doesn't exactly cover the Persian rows."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Get it from the repo (splits/) or run sqe.freeze_fa_split(df) "
                                "on the raw Persian data once and commit the result.")
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_ids, test_ids = set(saved["dev_ids"]), set(saved["test_ids"])
    fa = df[df["language"] == "FA"]
    if dev_ids & test_ids:
        raise ValueError("Persian manifest has rows in both dev and test")
    if set(fa["row_key"]) != dev_ids | test_ids:
        raise ValueError("Persian manifest doesn't match the loaded Persian rows -- same dataset version?")
    return (fa[fa["row_key"].isin(dev_ids)].reset_index(drop=True),
            fa[fa["row_key"].isin(test_ids)].reset_index(drop=True))


# ---------------------------------------------------------------------------
# Optional extra features: VADER sentiment (English only)
# ---------------------------------------------------------------------------
N_VADER = 5


def vader_features(df):
    """VADER sentiment of the raw comment as an (n, 5) float32 array: neg, neu, pos, compound, is_en.
    VADER's lexicon is English, so Italian / Dutch / Persian rows get zeros and is_en = 0."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # only needed when USE_VADER is on

    analyzer = SentimentIntensityAnalyzer()
    rows = []
    for comment, lang in zip(df["yt_comment"], df["language"]):
        if lang == "EN":
            sc = analyzer.polarity_scores(preprocess_text(comment))
            rows.append([sc["neg"], sc["neu"], sc["pos"], sc["compound"], 1.0])
        else:
            rows.append([0.0] * N_VADER)
    return np.asarray(rows, dtype=np.float32)
