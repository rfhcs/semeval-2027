"""Run a trained model on a StereoQueerEval TSV and write a predictions file.

Works on any file in the task format (yt_title / yt_description / yt_comment columns),
e.g. the test set once it is released. The context, emoji setting and max length are
read from the run's results.json, so the input is built exactly as in training.
If the file has gold labels, it's scored with the organisers' official evaluation script.

Examples (from the repo root):
    python scripts/predict.py --model models/xlmr_taskB_full_stable_seed42/best \
        --input data/StereoQueerEval_training/StereoQueerEval_FA_development.tsv \
        --output fa_predictions.tsv
    python scripts/predict.py --model at0th3t/stereoqueereval-xlmr-baseline --task A \
        --context full --input path/to/test.tsv --output test_predictions.tsv
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="a run's best/ folder, or a Hugging Face model id")
    p.add_argument("--input", required=True, help="TSV in the task format")
    p.add_argument("--output", required=True, help="where to write the predictions TSV")
    p.add_argument("--task", choices=["A", "B"], help="default: from results.json")
    p.add_argument("--context", choices=["comment", "title_comment", "description_comment", "full"],
                   help="default: from results.json")
    p.add_argument("--emoji-descriptions", action=argparse.BooleanOptionalAction, default=None,
                   help="default: from results.json")
    p.add_argument("--max-length", type=int, help="default: from results.json, else 256")
    p.add_argument("--language", help="language code for every row (default: guessed from the file name)")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    # Settings saved with the run (results.json sits next to best/)
    saved = {}
    results_path = Path(args.model).expanduser() / ".." / "results.json"
    if results_path.exists():
        saved = json.loads(results_path.read_text(encoding="utf-8"))
        print("Using settings from", results_path.resolve())
    task = args.task or saved.get("task")
    context = args.context or saved.get("context")
    emoji_desc = args.emoji_descriptions if args.emoji_descriptions is not None else saved.get("emoji_descriptions", False)
    max_length = args.max_length or saved.get("max_length", 256)
    if not task or not context:
        p.error("no results.json next to the model: pass --task and --context")

    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import sqe_common as sqe
    from xlmr_pipeline import score_rows, write_predictions

    # ----- data -----
    df = pd.read_csv(args.input, sep="\t")
    match = re.search(r"_(EN|IT|NL|FA)_", Path(args.input).name)
    df["language"] = args.language or (match.group(1) if match else "?")
    df = sqe.add_clean_columns(df, emoji_descriptions=emoji_desc)
    texts = sqe.build_text(df, context).tolist()
    print(f"Task {task} | context {context} | emoji descriptions {emoji_desc} | {len(df)} rows")

    # ----- model -----
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    expected = sqe.TASKS[task]["labels"]
    if sorted(id2label.values()) != sorted(expected):
        sys.exit(f"Model labels {sorted(id2label.values())} don't match Subtask {task} labels {expected}")

    preds = []
    with torch.no_grad():
        for start in range(0, len(texts), args.batch_size):
            batch = tokenizer(texts[start:start + args.batch_size], truncation=True,
                              max_length=max_length, padding=True, return_tensors="pt").to(device)
            preds += np.argmax(model(**batch).logits.cpu().numpy(), axis=-1).tolist()
    pred_labels = [id2label[i] for i in preds]

    # ----- write + score if gold labels exist -----
    label_col = sqe.TASKS[task]["column"]
    write_predictions(df, pred_labels, args.output, label_col)
    print("Wrote", args.output)
    if label_col in df and df[label_col].notna().all():
        gold = df[label_col].astype(str).str.strip().str.lower().tolist()
        rows = score_rows(gold, pred_labels, df["language"], task, sqe.load_official_scorer(task),
                          Path(args.input).name)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
