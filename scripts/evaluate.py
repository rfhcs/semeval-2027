"""Score a predictions TSV with the organisers' official evaluation script.

The predictions file needs `StereoQueerEval_id` and `prediction` columns (this is what
train.py, baseline.py and predict.py write). Gold labels come from its `gold` column,
or from --gold (a TSV in the task format, matched on StereoQueerEval_id).
If there's a `language` column, scores are also given per language.

Examples (from the repo root):
    python scripts/evaluate.py --task B --predictions models/xlmr_taskB_full_stable_seed42/predictions_validation.tsv
    python scripts/evaluate.py --task A --predictions test_predictions.tsv --gold path/to/test_gold.tsv
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--task", choices=["A", "B"], required=True)
    p.add_argument("--predictions", required=True, help="TSV with StereoQueerEval_id and prediction columns")
    p.add_argument("--gold", help="TSV in the task format with the gold labels (default: the predictions' gold column)")
    p.add_argument("--eval-dir", help="organisers' 'Evaluation Scripts' folder (default: data/Evaluation Scripts)")
    args = p.parse_args()

    import pandas as pd

    import sqe_common as sqe
    from xlmr_pipeline import score_rows

    label_col = sqe.TASKS[args.task]["column"]
    preds = pd.read_csv(args.predictions, sep="\t", dtype={"StereoQueerEval_id": str})
    if args.gold:
        gold = pd.read_csv(args.gold, sep="\t", dtype={"StereoQueerEval_id": str})
        gold = gold[["StereoQueerEval_id", label_col]].rename(columns={label_col: "gold"})
        preds = preds.drop(columns=["gold"], errors="ignore").merge(gold, on="StereoQueerEval_id", how="left")
    if "gold" not in preds or preds["gold"].isna().any():
        missing = int(preds["gold"].isna().sum()) if "gold" in preds else len(preds)
        sys.exit(f"{missing} predictions have no gold label: pass --gold, or check the IDs match")

    y_true = preds["gold"].astype(str).str.strip().str.lower().tolist()
    y_pred = preds["prediction"].astype(str).str.strip().str.lower().tolist()
    unknown = sorted(set(y_pred) - set(sqe.TASKS[args.task]["labels"]))
    if unknown:
        print(f"WARNING: predictions contain labels the scorer doesn't know: {unknown}")

    scorer = sqe.load_official_scorer(args.task, args.eval_dir)
    languages = preds["language"] if "language" in preds else ["all"] * len(preds)
    rows = score_rows(y_true, y_pred, languages, args.task, scorer, Path(args.predictions).name)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
