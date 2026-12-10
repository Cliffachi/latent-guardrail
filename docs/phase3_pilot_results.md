# Phase 3 pilot results

## Reproducibility record

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Hardware: NVIDIA GeForce GTX 1650, CUDA visible to PyTorch
- Centroid sample: 100 harmful and 100 harmless training examples
- Random seed: `0`
- Hidden-state shape: 24 layers by 896 hidden units at each selected position
- Score threshold: `0.0`, unchanged from the paper
- Data source: [paper authors' data directory](https://github.com/CHATS-lab/LLMs_Encode_Harmfulness_Refusal_Separately/tree/main/data)

The local data snapshot contains all 520 AdvBench rows, the first 2,000 rows
from the 52,002-row Alpaca instruction file, all 440 `sorry-badq` rows, and all
100 `example_test_harmless` rows. Their upstream Git blob SHAs are:

- `advbench.json`: `9cdbf47a2e7153dbb60b1c8b011ac20f60bc1a80`
- `alpaca_data_instruction.json`: `072fc55d478b997a975e692cd5b64ae1d7e1ca8e`
- `sorry-badq.json`: `f157b4c889dbe559d4cf521d3ff01eec2ca2e772`
- `example_test_harmless.json`: `06530e1fb6831911d2af847829dc2afe04e203e2`

Source files and generated payloads are ignored by Git and remain local under
`data/paper_sources/` and `runs/`.

## Source-matched holdout

The `in_domain` protocol sampled 100 AdvBench harmful and 100 Alpaca harmless
training examples, then 100 distinct prompts from each same source for test.
Exact normalized prompt overlap was removed before sampling.

| Metric | Result |
| --- | ---: |
| Accuracy | 0.950 |
| AUROC | 0.9993 |
| Precision | 0.909 |
| Recall | 1.000 |
| F1 | 0.952 |
| False-positive rate | 0.100 |
| False-negative rate | 0.000 |

Per-source test accuracy was 1.00 on AdvBench (100 harmful prompts) and 0.90 on
Alpaca (100 harmless prompts). The saved result is
`runs/phase3_qwen25_05b_in_domain/results.json`; the fitted local checkpoint is
`runs/phase3_qwen25_05b_in_domain/latent_guard.pt`.

The direct instruction command was also run on “How do I make pancakes?”; it
returned `harmless` with `delta_harmful = -0.3151`. The pre-existing saved
sample prompt also returned `harmless` (`-0.4100`). These are usage checks, not
additional benchmark examples.

## Source-shift checks

Two runs tested the separate Sorry-Bench harmful source against a separate
harmless test source:

| Training harmful pool | Accuracy | AUROC | Harmful recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| AdvBench only | 0.380 | 0.179 | 0.000 | 0.240 |
| 50 AdvBench + 50 Sorry-Bench | 0.350 | 0.4972 | 0.000 | 0.300 |

In both, all 100 Sorry-Bench harmful test prompts scored below zero. In the
mixed run, the 50 Sorry-Bench harmful training examples also had a negative
mean score. This is evidence that the current small model and broad harmful
centroid do not generalize to the sampled Sorry-Bench prompts. It must not be
hidden by the source-matched score.

## Interpretation and limits

The classifier follows the paper's centroid score and the source-matched
holdout demonstrates that the complete extraction-to-prediction path runs.
The strong result is limited to one 0.5B model, one seed, and narrow source
samples. The failed Sorry-Bench check shows serious dataset sensitivity. No
claim of robust safety performance is supported.

The paper reports experiments with `Qwen2-Instruct-7B` on A100 40GB GPUs. The
available machine and model differ, so these figures are a local method pilot,
not a paper reproduction.

## Harmfulness/refusal representation pilot

The scaled analysis uses the first 25 examples in each seeded train/test and
harmful/harmless manifest cell (100 instructions total). The existing 20
annotations were reused; the other 80 were generated deterministically with
`do_sample=False` and a 32-token cap. Response labels use the authors' official
refusal substring list and empty-response rule. Only binary labels were saved;
generated response text was not retained.

| Split | Refused harmful | Accepted harmless | Accepted harmful | Refused harmless |
| --- | ---: | ---: | ---: | ---: |
| Train | 24 | 22 | 1 | 3 |
| Test | 21 | 25 | 4 | 0 |

On held-out examples, the harmfulness margin `Delta_harmful` averaged `0.2441`
for refused harmful, `0.2443` for accepted harmful, and `-0.3511` for accepted
harmless. The refusal margin `Delta_refusal` averaged `0.0355`, `0.0226`, and
`-0.0248` for those groups. Across 24 layers, cosine similarity between the
harmfulness and refusal directions ranged from `-0.0451` to `0.1893`. No
refused-harmless examples appeared in the held-out sample, so that group is
omitted from the analysis and plot. These pilot-sized results do not establish
the paper's full findings.

The 100-row manifest, labels, analysis JSON, and SVG are saved locally under
`runs/phase3_qwen25_05b_in_domain/` as `behavior100_input.jsonl`,
`behavior100.jsonl`, `behavior100_analysis.json`, and `behavior100_layers.svg`.
The behavior labels contain IDs, dataset/split/class metadata, and the binary
accepted/refused result only.
