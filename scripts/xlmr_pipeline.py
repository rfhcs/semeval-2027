"""Shared XLM-R fine-tuning pipeline used by baseline.py and train.py.

The two entry scripts only differ in their default settings; everything that actually
loads data, trains, predicts and scores lives here. Data handling comes from sqe_common.py
and scoring uses the organisers' official evaluation scripts (see sqe.load_official_scorer).

Nothing in here prints dataset text: only counts, label names, IDs and scores.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def build_parser(description, defaults):
    """Argument parser shared by baseline.py and train.py; `defaults` sets each script's own defaults."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--task", choices=["A", "B"], help="A = stereotype, B = hate speech")
    p.add_argument("--context", choices=["comment", "title_comment", "description_comment", "full"],
                   help="which fields go into the model input")
    p.add_argument("--emoji-descriptions", action=argparse.BooleanOptionalAction,
                   help="add English emoji names, e.g. '😂 (face with tears of joy)'")
    p.add_argument("--eval-persian", action=argparse.BooleanOptionalAction,
                   help="score the 100 Persian dev rows zero-shot after training")
    p.add_argument("--quick-test", action="store_true",
                   help="200 train / 100 validation rows and 1 epoch, just to check everything runs")
    p.add_argument("--seed", type=int, help="training seed (the train/val split is frozen and does not use it)")
    p.add_argument("--run-name", help="output folder name under models/ (default: built from the settings)")
    p.add_argument("--run-tag", help="added to the default run name so different settings don't overwrite each other")

    g = p.add_argument_group("model and hyperparameters")
    g.add_argument("--model-name")
    g.add_argument("--max-length", type=int, help="max tokens (XLM-R max is 512)")
    g.add_argument("--learning-rate", type=float)
    g.add_argument("--epochs", type=int, help="max epochs")
    g.add_argument("--warmup-ratio", type=float, help="linear warmup over this fraction of steps")
    g.add_argument("--early-stopping-patience", type=int,
                   help="stop after this many epochs without a macro-F1 improvement (0 = off)")
    g.add_argument("--train-batch-size", type=int)
    g.add_argument("--eval-batch-size", type=int)
    g.add_argument("--grad-accumulation", type=int)
    g.add_argument("--weight-decay", type=float)

    g = p.add_argument_group("paths (default: see 'Data setup' in README.md)")
    g.add_argument("--data-dir", help="StereoQueerEval_training folder (same as $SQE_DATA_DIR)")
    g.add_argument("--models-dir", help="where runs are saved (same as $SQE_MODELS_DIR)")
    g.add_argument("--eval-dir", help="organisers' 'Evaluation Scripts' folder (same as $SQE_EVAL_DIR)")
    g.add_argument("--keep-checkpoints", action="store_true",
                   help="keep the intermediate checkpoint-* folders (~3 GB each)")

    p.set_defaults(**defaults)
    return p


def parse_args(description, defaults, argv=None):
    args = build_parser(description, defaults).parse_args(argv)
    # Environment overrides used by older multi-seed runs (e.g. SQE_SEED=13)
    if "SQE_SEED" in os.environ:
        args.seed = int(os.environ["SQE_SEED"])
    if os.environ.get("SQE_QUICK_TEST") in ("1", "True"):
        args.quick_test = True
    # sqe_common reads these when it's imported, so set them first
    for flag, var in [("data_dir", "SQE_DATA_DIR"), ("models_dir", "SQE_MODELS_DIR"), ("eval_dir", "SQE_EVAL_DIR")]:
        if getattr(args, flag):
            os.environ[var] = str(Path(getattr(args, flag)).expanduser().resolve())
    return args


def import_sqe():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import sqe_common
    return sqe_common


def default_run_name(args, prefix):
    return (f"xlmr_task{args.task}_{prefix}{args.context}{'_emoji' if args.emoji_descriptions else ''}"
            f"{'_' + args.run_tag if args.run_tag else ''}_seed{args.seed}")


# ---------------------------------------------------------------------------
# Predictions and scoring
# ---------------------------------------------------------------------------
def write_predictions(frame, pred_labels, path, label_col=None):
    """TSV with one row per example: id, language, prediction (and gold if known). No text."""
    import pandas as pd

    out = pd.DataFrame({"StereoQueerEval_id": frame["StereoQueerEval_id"].to_numpy(),
                        "language": frame["language"].to_numpy(),
                        "prediction": list(pred_labels)})
    if label_col and label_col in frame:
        out.insert(2, "gold", frame[label_col].astype(str).str.strip().str.lower().to_numpy())
    out.to_csv(path, sep="\t", index=False)
    return out


def score_rows(gold, pred, languages, task, scorer, name):
    """Official macro-F1 + accuracy + per-class F1, overall and per language. Labels are strings."""
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    sqe = import_sqe()
    labels = sqe.TASKS[task]["labels"]
    gold, pred, languages = np.asarray(gold), np.asarray(pred), np.asarray(languages)

    def row(mask, set_name):
        y, p = gold[mask].tolist(), pred[mask].tolist()
        print(f"\n===== {set_name} (n={len(y)}) =====")
        print(classification_report(y, p, labels=labels, zero_division=0))
        per_class = f1_score(y, p, labels=labels, average=None, zero_division=0)
        return {"set": set_name, "n": len(y),
                "macro_f1": round(float(scorer(y, p)), 4),          # organisers' scorer
                "accuracy": round(float(accuracy_score(y, p)), 4),
                **{f"f1_{l}": round(float(s), 4) for l, s in zip(labels, per_class)}}

    rows = [row(np.ones(len(gold), dtype=bool), name)]
    langs = sorted(set(languages))
    if len(langs) > 1:
        rows += [row(languages == lang, f"{name} {lang}") for lang in langs]
    return rows


# ---------------------------------------------------------------------------
# Training run
# ---------------------------------------------------------------------------
def run(args, run_prefix=""):
    """Train XLM-R on the frozen split, then write the model, predictions, scores and results.json."""
    import numpy as np
    import pandas as pd
    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

    sqe = import_sqe()
    task = args.task
    labels = sqe.TASKS[task]["labels"]
    label_col = sqe.TASKS[task]["column"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    # Fail early, before training, if the official scorer is missing
    scorer = sqe.load_official_scorer(task)

    run_name = args.run_name or default_run_name(args, run_prefix)
    output_dir = sqe.MODELS_DIR / (run_name + ("_quicktest" if args.quick_test else ""))
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    print("Task", task, "| labels:", labels, "| run:", output_dir)
    print("Data folder:", sqe.DATA_DIR)
    print("Official scorer:", sqe.EVAL_DIR / sqe.OFFICIAL_SCORERS[task][0])
    print("GPU available:", torch.cuda.is_available())

    # ----- data -----
    df_all = sqe.load_data(sqe.TRAIN_LANGS)
    df_all = sqe.add_clean_columns(df_all, emoji_descriptions=args.emoji_descriptions)
    df_all["text"] = sqe.build_text(df_all, args.context)
    print("\n", sqe.data_report(df_all), sep="")

    train_df, val_df = sqe.load_frozen_split(df_all)
    overlap = sqe.video_overlap(train_df, val_df)
    print(f"\nTrain: {len(train_df)} | Validation: {len(val_df)} | overlapping videos: {overlap} (should be 0)")
    print("Train fingerprint:     ", sqe.split_fingerprint(train_df))
    print("Validation fingerprint:", sqe.split_fingerprint(val_df))
    print(f"\n{label_col} % -- TRAIN\n{sqe.label_distribution(train_df, task)}")
    print(f"{label_col} % -- VALIDATION\n{sqe.label_distribution(val_df, task)}")

    epochs = args.epochs
    if args.quick_test:
        train_df = train_df.sample(200, random_state=sqe.RANDOM_SEED).reset_index(drop=True)
        val_df = val_df.sample(100, random_state=sqe.RANDOM_SEED).reset_index(drop=True)
        epochs = 1
        print("\nQUICK TEST: using", len(train_df), "train /", len(val_df), "validation rows, 1 epoch")

    # ----- tokenize -----
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def to_dataset(frame):
        data = pd.DataFrame({"text": frame["text"], "labels": sqe.encode_labels(frame[label_col], task)})
        return Dataset.from_pandas(data, preserve_index=False).map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_length),
            batched=True, remove_columns=["text"])

    train_tokens, val_tokens = to_dataset(train_df), to_dataset(val_df)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels), label2id=label2id, id2label=id2label)

    # ----- train (best epoch picked on the official metric: macro-F1 over all classes) -----
    def compute_metrics(eval_pred):
        logits, y = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics = {"macro_f1": sqe.official_macro_f1(y, preds, task), "accuracy": accuracy_score(y, preds)}
        per_class = f1_score(y, preds, labels=list(range(len(labels))), average=None, zero_division=0)
        metrics.update({f"f1_{name}": score for name, score in zip(labels, per_class)})
        return metrics

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accumulation,
        num_train_epochs=epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )
    callbacks = ([EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
                 if args.early_stopping_patience and args.early_stopping_patience > 0 else [])
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokens,
        eval_dataset=val_tokens,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    trainer.train()

    val_curve = [{k: round(v, 4) if isinstance(v, float) else v for k, v in log.items()}
                 for log in trainer.state.log_history if "eval_macro_f1" in log]
    best_epoch = max(val_curve, key=lambda log: log["eval_macro_f1"])["epoch"]
    cols = ["epoch", "eval_loss", "eval_macro_f1", "eval_accuracy"] + [f"eval_f1_{l}" for l in labels]
    print("\nValidation curve:\n", pd.DataFrame(val_curve)[cols].to_string(index=False), sep="")
    print("Best epoch:", best_epoch)

    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))
    if not args.keep_checkpoints:
        for ckpt in output_dir.glob("checkpoint-*"):
            shutil.rmtree(ckpt)

    # ----- predict + score with the official scorer -----
    def predict(frame):
        logits = trainer.predict(to_dataset(frame)).predictions
        return [id2label[i] for i in np.argmax(logits, axis=-1)]

    val_pred = predict(val_df)
    val_gold = val_df[label_col].astype(str).str.strip().str.lower().tolist()
    write_predictions(val_df, val_pred, output_dir / "predictions_validation.tsv", label_col)
    results = score_rows(val_gold, val_pred, val_df["language"], task, scorer, "Validation")
    val_confusion = confusion_matrix(val_gold, val_pred, labels=labels).tolist()
    save_confusion_plot(val_confusion, labels, f"Subtask {task} -- validation confusion matrix",
                        output_dir / "confusion_validation.png")

    if args.eval_persian:
        fa_df = sqe.add_clean_columns(sqe.load_data(["FA"]), emoji_descriptions=args.emoji_descriptions)
        fa_df["text"] = sqe.build_text(fa_df, args.context)
        fa_pred = predict(fa_df)
        write_predictions(fa_df, fa_pred, output_dir / "predictions_persian.tsv", label_col)
        fa_gold = fa_df[label_col].astype(str).str.strip().str.lower().tolist()
        results += score_rows(fa_gold, fa_pred, fa_df["language"], task, scorer, "Persian (zero-shot)")

    # ----- summary -----
    print("\nSummary:\n", pd.DataFrame(results).to_string(index=False), sep="")
    run_info = {
        "task": task, "context": args.context, "emoji_descriptions": args.emoji_descriptions,
        "model": args.model_name, "max_length": args.max_length, "learning_rate": args.learning_rate,
        "epochs": epochs, "warmup_ratio": args.warmup_ratio,
        "early_stopping_patience": args.early_stopping_patience,
        "train_batch_size": args.train_batch_size, "grad_accumulation": args.grad_accumulation,
        "weight_decay": args.weight_decay, "quick_test": args.quick_test, "seed": args.seed,
        "best_epoch": best_epoch, "val_confusion_matrix": val_confusion, "val_curve": val_curve,
        "train_fingerprint": sqe.split_fingerprint(train_df),
        "scored_with": sqe.OFFICIAL_SCORERS[task][0], "results": results,
    }
    (output_dir / "results.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print("\nSaved model, predictions and results.json to", output_dir)
    return run_info


def save_confusion_plot(matrix, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    disp = ConfusionMatrixDisplay(np.asarray(matrix), display_labels=labels)
    disp.plot(cmap="Blues", xticks_rotation=30)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
