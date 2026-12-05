"""XLM-R baseline (script version of notebooks/training/XLMR_Baseline.ipynb).

Fine-tunes xlm-roberta-base with the original baseline settings: full context
(Title + Description + Comment), no emoji descriptions, 3 epochs, lr 2e-5, no warmup and
no early stopping, best epoch kept by validation macro-F1. Uses the frozen
split in splits/ and scores with the organisers' official evaluation script.

Examples (from the repo root):
    python scripts/baseline.py                  # Subtask A baseline
    python scripts/baseline.py --task B         # same baseline settings on Subtask B
    python scripts/baseline.py --quick-test     # check everything runs in a few minutes

Output: models/xlmr_task<A|B>_baseline_full_seed42/
    best/                        model + tokenizer
    predictions_validation.tsv   id, language, gold, prediction
    predictions_persian.tsv      same for the 100 Persian dev rows (zero-shot)
    confusion_validation.png
    results.json                 settings, split fingerprint and official scores
"""

import xlmr_pipeline

BASELINE_DEFAULTS = dict(
    task="A",
    context="full",
    emoji_descriptions=False,
    eval_persian=True,
    seed=42,
    run_name=None,
    run_tag="",
    model_name="FacebookAI/xlm-roberta-base",
    max_length=256,
    learning_rate=2e-5,
    epochs=3,
    warmup_ratio=0.0,
    early_stopping_patience=0,
    train_batch_size=8,
    eval_batch_size=16,
    grad_accumulation=2,
    weight_decay=0.01,
)

if __name__ == "__main__":
    args = xlmr_pipeline.parse_args(__doc__.split("\n\n")[0], BASELINE_DEFAULTS)
    xlmr_pipeline.run(args, run_prefix="baseline_")
