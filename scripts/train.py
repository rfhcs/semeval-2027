"""Train an XLM-R classifier for Subtask A or B (script version of notebooks/training/XLMR_Train.ipynb).

Same settings as the notebook: up to 10 epochs with 10% linear warmup, early stopping after
3 epochs without a validation macro-F1 improvement, frozen train/validation split
from splits/, Persian scored zero-shot. Final scores come from the organisers'
official evaluation scripts.

Examples (from the repo root):
    python scripts/train.py --task B --quick-test          # check everything runs
    python scripts/train.py --task B                       # real run
    python scripts/train.py --task A --context comment --emoji-descriptions
    python scripts/train.py --task B --learning-rate 1e-5 --run-tag lr1e-5
    for s in 13 42 87; do python scripts/train.py --task B --seed $s; done

Output: models/xlmr_task<A|B>_<context>[_emoji][_<tag>]_seed<seed>/
    best/                        model + tokenizer
    predictions_validation.tsv   id, language, gold, prediction
    predictions_persian.tsv      same for the 100 Persian dev rows (zero-shot)
    confusion_validation.png
    results.json                 settings, validation curve, split fingerprint and official scores

Run `python scripts/train.py --help` for every option.
"""

import xlmr_pipeline

TRAIN_DEFAULTS = dict(
    task="B",
    context="full",
    emoji_descriptions=False,
    eval_persian=True,
    seed=42,
    run_name=None,
    run_tag="stable",
    model_name="FacebookAI/xlm-roberta-base",
    max_length=256,
    learning_rate=2e-5,
    epochs=10,                    # max; early stopping picks the best (Mosbach et al. 2021)
    warmup_ratio=0.1,
    early_stopping_patience=3,
    train_batch_size=8,
    eval_batch_size=16,
    grad_accumulation=2,
    weight_decay=0.01,
)

if __name__ == "__main__":
    args = xlmr_pipeline.parse_args(__doc__.split("\n\n")[0], TRAIN_DEFAULTS)
    xlmr_pipeline.run(args)
