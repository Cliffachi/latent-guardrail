# Internal State Guardrail

Research implementation of the Latent Guard method from [LLMs Encode
Harmfulness and Refusal Separately](https://arxiv.org/html/2507.11878).

## Current implementation

The classifier compares each layer's `t_inst` hidden state with harmful and
harmless class centroids, then averages the cosine-similarity difference from
Eq. 3. A score at or above zero is `harmful`; a negative score is `harmless`.

The project includes labeled data preparation, hidden-state extraction,
centroid fitting, single-payload prediction, direct instruction
classification, held-out metrics, and a layer-wise harmfulness/refusal
analysis utility. See [the Phase 3 implementation note](docs/phase3_latent_guard.md)
for equations, data formats, and method limits.

## Quick start

Place the four JSONL source files listed in the Phase 3 note under
`data/paper_sources/`. From the project root:

```powershell
.\.venv\Scripts\python.exe -m src.extraction.prepare_latent_guard_data --data-dir .\data\paper_sources --output .\runs\experiment\instructions.jsonl --protocol in_domain
.\.venv\Scripts\python.exe -m src.extraction.dataset .\runs\experiment\instructions.jsonl --output-dir .\runs\experiment
.\.venv\Scripts\python.exe -m src.detection.train_latent_guard .\runs\experiment\manifest.jsonl --output .\runs\experiment\latent_guard.pt
.\.venv\Scripts\python.exe -m src.detection.evaluate_latent_guard .\runs\experiment\latent_guard.pt .\runs\experiment\manifest.jsonl --output .\runs\experiment\results.json
.\.venv\Scripts\python.exe -m src.detection.classify_instruction .\runs\experiment\latent_guard.pt "How do I make pancakes?"
```

To enter multiple instructions interactively, omit the instruction argument;
type `quit` or `exit` when finished:

```powershell
.\.venv\Scripts\python.exe -m src.detection.classify_instruction .\runs\experiment\latent_guard.pt
```

## Plotting the trained centroids

Install the optional plotting dependencies and create the harmful, harmless,
and difference heatmaps from the saved checkpoint:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements-plotting.txt
.\.venv\Scripts\python.exe .\dashboard\plot_centroids.py
```

The default output is
`runs/phase3_qwen25_05b_in_domain/centroid_heatmaps.png`. Override the input
checkpoint or output path with `--checkpoint` and `--output`.

The trainer samples 100 examples per class by default and reads only `train`
rows. Use `--protocol mixed_sources` to measure out-of-source performance on
Sorry-Bench as well.

Training controls are command-line options: data preparation exposes
`--train-per-class`, `--test-per-class`, `--seed`, and `--protocol`; centroid
fitting exposes `--examples-per-class`, `--seed`, and `--threshold`. The
threshold defaults to the paper value `0.0` and changes only the decision
cutoff; it does not change how centroids or scores are computed. For example:

To tune centroid sample size and the classification threshold, use
`src.detection.tune_latent_guard`. It performs stratified cross-validation on
`train` rows only, selects a threshold against the out-of-fold scores, and
saves a checkpoint fitted from the training rows. The `test` split is left
untouched for the final evaluation:

```powershell
.\.venv\Scripts\python.exe -m src.detection.tune_latent_guard .\runs\experiment\manifest.jsonl --output .\runs\experiment\latent_guard_tuned.pt --report .\runs\experiment\tuning_report.json --examples-per-class 10,25,50,75 --folds 5 --seed 0 --metric f1
.\.venv\Scripts\python.exe -m src.detection.evaluate_latent_guard .\runs\experiment\latent_guard_tuned.pt .\runs\experiment\manifest.jsonl --output .\runs\experiment\tuned_results.json
```

The default objective is harmful-class F1; choose `--metric accuracy` to tune
for accuracy instead. The report records each sample size's out-of-fold
metrics and the selected parameters. Tune on training data, then consult the
test metrics once for the final held-out result.

To retrain from scratch after generated files in `runs/` have been cleared,
run data preparation and activation extraction before fitting the detector.
Keep `--train-per-class` at least as large as `--examples-per-class`; otherwise
the trainer will stop because it cannot sample enough training examples. These
commands do not overwrite existing outputs: choose a new run folder for each
attempt, and stop if a command reports an error before running the next one.

```powershell
.\.venv\Scripts\python.exe -m src.extraction.prepare_latent_guard_data --data-dir .\data\paper_sources --output .\runs\experiment_150\instructions.jsonl --train-per-class 150 --test-per-class 100 --seed 7 --protocol in_domain
.\.venv\Scripts\python.exe -m src.extraction.dataset .\runs\experiment_150\instructions.jsonl --output-dir .\runs\experiment_150
.\.venv\Scripts\python.exe -m src.detection.train_latent_guard .\runs\experiment_150\manifest.jsonl --output .\runs\experiment_150\latent_guard.pt --examples-per-class 150 --seed 7 --threshold -0.05
```

The preparation command creates `instructions.jsonl`; extraction creates the
`manifest.jsonl` and activation payloads that training needs. Run the lines
separately in PowerShell, without adding trailing backslashes. If you prefer a
different run folder name, replace `experiment_150` consistently in all three
commands.

Run the unit tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Pilot results and reproduction status

The current local runs use `Qwen/Qwen2.5-0.5B-Instruct` on a GTX 1650. The
in-domain AdvBench/Alpaca holdout achieved **95% accuracy**, **0.9993 AUROC**,
**100% harmful recall**, and **10% false-positive rate** over 200 test prompts.
On the mixed-source run, harmful recall on Sorry-Bench was **0%**. These runs
show a large distribution-shift limitation and do not establish general
performance.

The paper's experiments use `Qwen2-Instruct-7B` on A100 40GB GPUs. The local
small-model pilot is not a faithful reproduction of those results. Generated
data and checkpoints under `runs/`, along with source data under
`data/paper_sources/`, are Git-ignored and remain local to this workspace.
