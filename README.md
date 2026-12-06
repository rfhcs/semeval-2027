# CSCI-LING 5832 - NLP - [SemEval 2027](https://semeval.github.io/SemEval2027/tasks.html)

For this course, we will be completing subtasks A and B. Note: Due to the nature of the dataset as well as the guidelines of this specific task, the dataset will not be uploaded into this repository. Please reach out to team members for any further questions or inquires.

## Table of Contents

* [Task Description](#task-description)
* [Dataset](#dataset)
* [Data setup](#data-setup)
* [Repository Layout](#repository-layout)
* [Training](#training-models-subtask-a-and-b)
   * [With scripts](#with-the-scripts-recommended)
   * [With notebooks](#with-the-notebooks)
* [Running on Google Colab](#running-on-google-colab-free-gpu)
* [Troubleshooting](#troubleshooting)
   * [Data use rules](#data-use-rules-on-colab)
* [How to participate](#how-to-participate)
* [Terms of use](#terms-of-use-for-this-tasks-dataset)
* [Further rules](#further-rules-on-data-use-tools-and-resources)



## [Task 8: StereoQueerEval: Identification of Stereotypes and Hate Speech Targeting the LGBTQIA+ Community](https://stereoqueereval.github.io/#about)

## Task Description

Participants are asked to classify a YouTube user’s comment using the corresponding video title and description as contextual information. The challenge is organized into three subtasks:

- Subtask (A) Stereotype Detection: A binary classification task checking whether the comment contains a stereotype about LGBTQIA+ people.
- Subtask (B) Hate Speech Classification: A multiclass classification task distinguishing whether the comment expresses (i) explicit hate, (ii) implicit hate, or (iii) non-hateful or supportive content toward LGBTQIA+ individuals.
- Subtask (C) Target & Identity Identification: A multilabel, multiclass task that, for hateful comments only, identifies both the target type (individual or group) and any specific LGBTQIA+ identities referenced in the comment.

The task covers 4 languages across different cultural and geographical contexts:

- English: A high-resource global lingua franca with broad online coverage, enabling comparisons with many existing NLP benchmarks.
- Italian: A Romance mid‑resource language that extends earlier work and offers continuity within European research on LGBTQIA+ hate speech.
- Dutch: A mid‑resource Germanic language underrepresented in queer-focused NLP, providing Northern/Western European perspectives.
- Persian: A low‑resource Indo‑Iranian language that introduces culturally distinct patterns of discourse rarely covered in queer research. Note that the Persian data will be released for testing only.

## Dataset

Link to the dataset: https://drive.google.com/drive/folders/1LNWHfLLoB5dAQQy4yUg0tYcLOqNQIMYL?usp=drive_link
Note: due to the nature of this task, the dataset will have restricted access for just the team members working on this task. 
Check the "Terms of Use for this task's dataset" section for more details.

## Data setup

To avoid discrepancies on different machines, **the notebooks no longer contain personal data paths**. Each notebook finds the data like this:

1. If the environment variable `SQE_DATA_DIR` is set, it uses that folder.
2. Otherwise it uses `data/StereoQueerEval_training/` at the root of the repo. This works no matter which subfolder the notebook is in.

Pick **one** of these:

- **Option A (easiest):** unzip the dataset into the repo so you have `data/StereoQueerEval_training/StereoQueerEval_EN_training.tsv`, etc. The `data/` folder is gitignored, so it will never be committed.
- **Option B (keep the data elsewhere):** point `SQE_DATA_DIR` at your `StereoQueerEval_training` folder once, then restart VS Code/Jupyter so it picks the variable up.
  - Windows (PowerShell): `setx SQE_DATA_DIR "D:\path\to\StereoQueerEval_training"`
  - macOS/Linux: add `export SQE_DATA_DIR="/path/to/StereoQueerEval_training"` to your `~/.zshrc` or `~/.bashrc`

Shared outputs are also found from the repo root: the frozen split lives in `splits/` (committed), and trained models go to `models/` (gitignored).

**Note on older commits:** commits before this section was added hard-code a local path (`D:\CU Boulder\...`) in the notebooks. That's why some diffs and commit messages mention path changes. Those paths have been replaced by the lookup above, so please don't commit edits to the `PATHING` cells.

## Repository layout

```
semeval-2027/
├── sqe_common.py              # shared data code: loading, cleaning, emoji, model input, frozen split, labels, official scorer
├── scripts/                   # command-line versions of the training notebooks (run from the repo root)
│   ├── baseline.py            # XLM-R baseline (original settings: full context, 3 epochs, no early stopping)
│   ├── train.py               # XLM-R for Subtask A or B (warmup + early stopping), all settings as flags
│   ├── predict.py             # run a trained model on any task-format TSV (e.g. the test set)
│   ├── evaluate.py            # score a predictions TSV with the organisers' official script
│   └── xlmr_pipeline.py       # shared training/scoring code used by baseline.py and train.py
├── notebooks/
│   ├── training/              # XLMR_Baseline, XLMR_Train, XLMR_Train_TwoModel, HF_storingModel, Colab_RunScripts
│   └── data_exploration/      # dataPrep, viewData, overlap audit, emoji experiment (+ their CSV outputs)
├── splits/                    # frozen train/validation split (committed)
├── docs/NotesForReport.md     # notes for the technical report
├── data/                      # dataset + organisers' "Evaluation Scripts" (gitignored)
└── models/                    # trained runs (gitignored)
```

Notebooks find `sqe_common.py`, `splits/`, `data/` and `models/` from the repo root, so they work from their subfolders.

## Training models (Subtask A and B)

- `sqe_common.py` holds all the shared data code: loading, cleaning, emoji handling, building the model input, the frozen split, labels and the official metric. Change things there, not in individual notebooks or scripts.
- The scripts score with the organisers' own `task_a_evaluation.py` / `task_b_evaluation.py`, loaded unchanged from `data/Evaluation Scripts/` (or `$SQE_EVAL_DIR`).

### With the scripts (recommended)

Run from the repo root with the project's Python environment:

```bash
python scripts/baseline.py --quick-test          # check everything runs (a few minutes)
python scripts/baseline.py --task A              # original baseline
python scripts/train.py --task B                 # current training setup
python scripts/train.py --task A --context comment --emoji-descriptions --run-tag try1
python scripts/train.py --help                   # every setting (learning rate, epochs, warmup, paths, ...)
```

Each run writes to `models/<run name>/`: `best/` (model + tokenizer), `predictions_validation.tsv` and `predictions_persian.tsv` (ID, language, gold, prediction, no text), `confusion_validation.png`, and `results.json` (settings, split fingerprint, per-language and Persian zero-shot scores).

Score or re-score any predictions file, or predict on a new file (e.g. the test set):

```bash
python scripts/evaluate.py --task B --predictions models/xlmr_taskB_full_stable_seed42/predictions_validation.tsv
python scripts/predict.py --model models/xlmr_taskB_full_stable_seed42/best --input path/to/test.tsv --output test_predictions.tsv
python scripts/evaluate.py --task B --predictions test_predictions.tsv --gold path/to/test_gold.tsv
```

### With the notebooks

- `notebooks/training/XLMR_Train.ipynb` trains XLM-R for either subtask. Set `TASK = "A"` or `"B"` (and optionally `CONTEXT` / `EMOJI_DESCRIPTIONS`) in the settings cell and run all cells. Set `QUICK_TEST = True` first to check everything runs in a few minutes.
- Each run saves its model and a `results.json` (per-language and Persian zero-shot scores) to `models/<run name>/`.

## Running on Google Colab (free GPU)

Fine-tuning XLM-R can run a laptop out of memory, so it's easier to train on Colab's free GPU. `XLMR_Train.ipynb` already has a Colab setup cell near the top and a save cell at the end. Both are skipped automatically when you run the notebook locally.

**Before you start:** you need to have signed the Data Usage Agreement and have access to the team's dataset folder in Google Drive (see [Dataset](#dataset)).

### 1. Put the project files in your Google Drive

Create a folder in your Drive, e.g. `MyDrive/semeval-2027`, and upload these from the repo into it, keeping the same layout:

```
semeval-2027/
├── sqe_common.py
├── XLMR_Train.ipynb          # from notebooks/training/ (top level is fine on Drive)
└── splits/
    └── en_it_nl_seed42_manifest.json
```

**Prefer the scripts?** Upload `scripts/` as well, open `notebooks/training/Colab_RunScripts.ipynb` in Colab, edit its **SETTINGS** cell (folder paths, `SCRIPT = "train"` or `"baseline"`, `TASK`, `QUICK_TEST`, and any extra flags in `EXTRA_ARGS`), and **Run all**. It also needs the organisers' `Evaluation Scripts` folder (set `EVAL_DIR`). It trains on Colab's local disk, shows the scores and confusion matrix, then copies the finished run to `semeval-2027/models/` on Drive.

The split manifest is required: it guarantees Colab trains and evaluates on exactly the same train/validation split as everyone else.

### 2. Make the dataset visible to Colab

Open the team's dataset folder in Drive, then use **Organize → Add shortcut → My Drive**. Colab can only see folders that are in (or shortcut into) your own Drive. Note the path to the `StereoQueerEval_training` folder, e.g. `MyDrive/StereoQueerEval_SemEval-2027/StereoQueerEval_training`.

### 3. Open the notebook and pick a GPU

1. In Drive, right-click `XLMR_Train.ipynb` → **Open with → Google Colaboratory**.
2. **Runtime → Change runtime type → T4 GPU → Save.**

### 4. Point the setup cell at your folders

In the **GOOGLE COLAB SETUP** cell, edit the two paths to match your Drive:

```python
PROJECT_DIR = "/content/drive/MyDrive/semeval-2027"   # folder from step 1
DATA_DIR = "/content/drive/MyDrive/StereoQueerEval_SemEval-2027/StereoQueerEval_training"  # folder from step 2
```

Keep the `%pip install ...` cell below it **commented out**. It pins older numpy/pandas versions that would replace Colab's own and force a runtime restart. The setup cell installs everything Colab is missing.

### 5. Run it

1. In the **SETTINGS** cell, set `TASK = "A"` or `"B"` and `QUICK_TEST = True`.
2. **Runtime → Run all.** Allow Drive access when asked. The setup cell should print `Colab ready | GPU: GPU 0: Tesla T4 (...)`, and the quick test should finish in a few minutes.
3. Set `QUICK_TEST = False` and **Run all** again for the real training run.

### 6. Where the results go

Training checkpoints (about 3 GB each) are written to Colab's local disk and deleted when the session ends, so they don't fill up your Drive. The last cell copies only the final model (about 1 GB) and `results.json` to Drive:

```
MyDrive/semeval-2027/models/xlmr_task<A|B>_<context>_seed42/
├── best/           # model + tokenizer, load with from_pretrained(...)
└── results.json    # settings, split fingerprint, per-language + Persian scores
```

To share the model with the team, upload `best/` to the team's private Hugging Face repo as in `HF_storingModel.ipynb`.

### Troubleshooting

| Message | Fix |
|---|---|
| `sqe_common.py not found` / `splits/... not found` | `PROJECT_DIR` is wrong, or a file from step 1 is missing. |
| `Dataset folder not found` | `DATA_DIR` is wrong, or the shortcut from step 2 is missing. Browse `/content/drive/MyDrive` in Colab's file panel to find the right path. |
| `GPU: NONE` | Change the runtime type to T4 GPU (step 3), then run all again. |
| `Manifest doesn't match the loaded data` | The data folder doesn't match the team's dataset version. Check you're pointing at the shared `StereoQueerEval_training` folder. |
| Session disconnected mid-training | Free Colab sessions time out when idle. Keep the tab open and run again. Nothing is saved to Drive until the last cell. |

### Data-use rules on Colab

The task rules allow cloud GPUs as long as only people who signed the agreement can access them (rule 2.2 below):

- Only run this from your own Google account, and don't share the Colab notebook with anyone who hasn't signed the agreement.
- Don't save notebook outputs that show dataset text (example inputs, data tables) to a shared or public location. Clear outputs (**Edit → Clear all outputs**) before sharing a notebook.
- The data is read from the restricted team folder and never copied into your project folder. Checkpoints on Colab's disk are deleted when the session ends.

## How to participate

If you would like to take part in the Identification of Stereotypes and Hate Speech Targeting the LGBTQIA+ Community (StereoQueerEval) at SemEval 2027 shared task and obtain the data:

- [x] Please complete the Data Usage Agreement. You will be added to the Google Group within 24 hours and will receive the password for the data ZIP archive.
- [x] Download the data from GitHub, together with the guidelines.
- [ ] Submit your runs on Codabench (available starting from October).
- [ ] Write the technical report that should include a brief description of your approach, focusing on the adopted algorithms, models and resources, a summary of your experiments, and an analysis of the obtained results.

## Terms of Use for this task's dataset

Terms of Use
By accessing or using this dataset, you agree to the following terms.

1. Permitted Use
   This dataset may be used only for academic, non-commercial research, and solely for participation in the StereoQueerEval shared task or directly related research.

2. No Redistribution
   You may not share, publish, or redistribute the raw dataset, or any substantial portion of it, to third parties in any form. This includes, but is not limited to, public repositories, websites, and supplementary materials.

3. No Commercial Use
   You may not use the dataset, or any derivative of it, for commercial purposes of any kind.

4. Retention
   You may keep the dataset after the shared task concludes for ongoing non-commercial research, provided you continue to comply with all other terms listed here.

5. Ethical Use
   This dataset contains content related to LGBTQ+ communities and stereotypes. Please handle it with care and respect. You may not use the dataset, any outputs derived from it, or any models trained on it in ways that could target, harm, discriminate against, or demean LGBTQ+ individuals or communities.

# Further Rules on data use, tools and resources

2.1 May we send data to commercial LLM APIs?
Yes. This case is not covered by term 2 of the agreement. That said, we encourage the use of open-source models over commercial ones.

2.2 May we use a private rented cloud GPU for fine-tuning?
Yes, provided that only people who have signed the agreement can access the machine and that the data is deleted from it when your participation ends.

2.3 Are pretrained encoders and open-weight LLMs allowed?
Yes, when run on your own hardware. Please name the models in your system description paper.

2.4 Are there restrictions on using LLMs for prompting, fine-tuning or synthetic data generation?
No, there are no restrictions. Please report the models, versions and prompts used, and confirm that no test instances were used.

2.5 May we use external datasets or unlabeled data?
Yes. All publicly available labeled and unlabeled data may be used for training, pre-fine-tuning or continued pre-training, as long as they do not overlap with the test data. Please cite all resources in your system paper.

2.6 May we use the gold labels from other subtasks (e.g. stereotype and target labels) as auxiliary training targets?
Yes. Training labels from all subtasks may be used as auxiliary targets. We place no restrictions on what you decide to use.

2.7 May the 100 Persian development examples be used for training?
Yes. They were released so participants could see what the data looks like, and using them for training is not restricted.

2.8 May team members share the data with each other?
Yes, between people who have each signed the agreement, and with no one else. A colleague who has not signed must sign before getting access.
