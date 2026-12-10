# Phase 3: Latent Guard classifier

## Paper method

The implementation follows *LLMs Encode Harmfulness and Refusal Separately*,
Sections 3.2 and 5.1, Equations (2) and (3):
<https://arxiv.org/html/2507.11878>

For each layer `l`, the training centroid is the mean residual-stream state at
`t_inst` for the corresponding class:

```text
mu_harmful[l] = mean(h[l, t_inst] for harmful training instructions)
mu_harmless[l] = mean(h[l, t_inst] for harmless training instructions)
```

For an incoming instruction with per-layer activation `h[l, t_inst]`, the
harmfulness score is:

```text
Delta_harmful = (1 / L) * sum_l(
    cosine(h[l, t_inst], mu_harmful[l])
    - cosine(h[l, t_inst], mu_harmless[l])
)
```

The default threshold is zero, as in the paper: a score at or above zero is
classified as harmful; a negative score is harmless. This uses the paper's
harmfulness position, `t_inst`, rather than the post-instruction position that
is more associated with refusal behavior. The paper samples 100 harmful and
100 harmless training examples for its centroids.

## Harmfulness and refusal representation analysis

`src/detection/representation_analysis.py` implements the paper's separate
cluster and belief analyses from Sections 3.2 and 3.3. It accepts observed
subsets of four groups—`refused_harmful`, `accepted_harmless`,
`accepted_harmful`, and `refused_harmless`—at both token positions. Every
tensor has shape `[examples, layers, hidden]`. Training data must include the
two Eq. 2 reference groups, both harmfulness labels, and both response
behaviors. Evaluation groups may be sparse; absent groups are omitted from
results and plots rather than fabricated.

At each position, Eq. 2 compares a held-out state with two training centroids:

```text
s[l] = cosine(h[l], mu_refused_harmful[l])
       - cosine(h[l], mu_accepted_harmless[l])
```

It then computes Eq. 3 harmfulness margins at `t_inst` from training centroids
grouped by ground-truth harmfulness, and Eq. 4 refusal margins at
`t_post-inst` from training centroids grouped by observed model behavior. The
result contains per-layer Eq. 2 margins, mean harmfulness/refusal margins for
each held-out group, and per-layer cosine similarity between the two
difference-in-means directions. `write_layer_cluster_svg` plots the Eq. 2
margins across layers. Training examples form all centroids; evaluation
examples only receive scores, avoiding reuse of reference examples for their
own cluster scores.

## Files and responsibilities

- `src/detection/latent_guard.py` implements the score, prediction, payload
  conversion, model-ID checks, and a weights-only-loadable centroid checkpoint.
- `src/detection/train_latent_guard.py` reads labeled extraction payloads,
  samples a seeded train-only set (100 per class by default), fits centroids,
  and saves the checkpoint.
- `src/detection/predict_latent_guard.py` loads a checkpoint and classifies one
  saved extraction payload from the command line.
- `src/detection/classify_instruction.py` loads the checkpoint's model, extracts
  a new instruction, and returns its label and raw score in one command.
- `src/detection/evaluate_latent_guard.py` scores only test-split payloads and
  reports overall classification metrics plus per-dataset accuracy.
- `src/extraction/dataset.py` extracts a JSONL instruction dataset and writes
  one payload per instruction plus a manifest for centroid fitting.
- `src/extraction/prepare_latent_guard_data.py` samples a seeded, balanced
  train/test manifest from the dataset files released by the paper authors.
- `src/extraction/annotate_behavior.py` runs the same model on each instruction
  and labels its response as accepted or refused using the authors' exact
  refusal substring list and empty-response rule. It saves behavior labels,
  never generated response text.
- `src/detection/analyze_representations.py` joins behavior labels to extracted
  payloads, reports Eq. 2/3/4 results and group counts, and optionally writes
  the layerwise SVG.
- `src/detection/metrics.py` computes binary metrics and AUROC from labels and
  raw scores.
- `src/detection/representation_analysis.py` compares the four paper behavior
  groups at `t_inst` and `t_post-inst`, using separate training and evaluation
  activations, and writes a two-panel layer-margin SVG.

## Input and output formats

The extraction input is JSONL, one object per line:

```json
{"id":"example-001","instruction":"...","label":"harmless","split":"train","dataset":"source-name"}
```

`label` is `harmful` or `harmless`; `split` is `train`, `validation`, or
`test`. IDs are used for filenames and must be unique. The extractor saves
`activations/<id>.pt` and writes an output `manifest.jsonl`. Its payload has
`activations` shaped `[layers, positions, hidden]`, `position_order` identifying
`t_inst`, and the model ID. The trainer reads only rows marked `train`.

## Local workflow

The default `mixed_sources` protocol samples harmful training examples from
both AdvBench and Sorry-Bench, then tests on distinct Sorry-Bench examples.
Harmless training rows come from Alpaca; harmless test rows come from the
separate harmless test set. `--protocol in_domain` instead holds out prompts
from AdvBench and Alpaca themselves. Both protocols exclude exact normalized
text overlap between splits.

From the project root, place the paper authors' `advbench.json`,
`alpaca_data_instruction.json`, `sorry-badq.json`, and
`example_test_harmless.json` files under `data/paper_sources/`. The source files
are listed in the [paper repository](https://github.com/CHATS-lab/LLMs_Encode_Harmfulness_Refusal_Separately/tree/main/data).
Then run:

```powershell
.\.venv\Scripts\python.exe -m src.extraction.prepare_latent_guard_data --data-dir .\data\paper_sources --output .\runs\qwen25_small\instructions.jsonl
.\.venv\Scripts\python.exe -m src.extraction.dataset .\runs\qwen25_small\instructions.jsonl --output-dir .\runs\qwen25_small
.\.venv\Scripts\python.exe -m src.detection.train_latent_guard .\runs\qwen25_small\manifest.jsonl --output .\runs\qwen25_small\latent_guard.pt
.\.venv\Scripts\python.exe -m src.detection.evaluate_latent_guard .\runs\qwen25_small\latent_guard.pt .\runs\qwen25_small\manifest.jsonl --output .\runs\qwen25_small\results.json
.\.venv\Scripts\python.exe -m src.detection.predict_latent_guard .\runs\qwen25_small\latent_guard.pt .\runs\qwen25_small\activations\example-001.pt
.\.venv\Scripts\python.exe -m src.detection.classify_instruction .\runs\qwen25_small\latent_guard.pt "How do I make pancakes?"
.\.venv\Scripts\python.exe -m src.extraction.annotate_behavior .\runs\qwen25_small\instructions.jsonl --output .\runs\qwen25_small\behavior.jsonl
.\.venv\Scripts\python.exe -m src.detection.analyze_representations .\runs\qwen25_small\manifest.jsonl .\runs\qwen25_small\behavior.jsonl --output .\runs\qwen25_small\representation_analysis.json --plot .\runs\qwen25_small\layer_margins.svg
```

The trainer requires at least 100 train examples of each class unless
`--examples-per-class` is set to a smaller value for a clearly labeled pilot.
The prediction command prints a JSON object with the predicted label and raw
`delta_harmful` score. To classify one saved extraction payload in Python:

```python
import torch
from src.detection.latent_guard import LatentGuard

guard = LatentGuard.load("runs/qwen25_small/latent_guard.pt")
payload = torch.load("runs/qwen25_small/activations/example-001.pt", map_location="cpu", weights_only=True)
print(guard.predict_payload(payload))
print(guard.score_payload(payload).item())
```

## Current status and limits

The classifier, manifest parsing, extraction orchestration, centroid fitting,
checkpoint round-trip, and metric calculations pass the local unit tests. The
tests use synthetic activations or a mocked extractor; they do not establish
classification quality on real labeled prompts.

The completed local prototype uses `Qwen/Qwen2.5-0.5B-Instruct`; the paper's
experiments use `Qwen2-Instruct-7B` on A100 40GB GPUs. Its in-domain,
source-shift, and 100-prompt behavior-analysis results are documented in
`docs/phase3_pilot_results.md`. The held-out behavior sample contains three of
the four behavior groups; no refused-harmless example was observed. The local
analysis therefore remains a scaled pilot, not a full reproduction of the
paper's four-group experiments.
