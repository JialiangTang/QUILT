# Learning to Replace Pruned Experts with Static Biases via Quantum Observable Encoding

Code for expert pruning, observable-encoded grouped-PQC recovery, ablations, and evaluation on GLM-4.7-Flash and Moonlight-16B-A3B-Instruct.

## Method

For each MoE layer, the method ranks routed experts with MAN's mean output-norm score and retains either 24 or 32 of the 64 experts. A shared eight-qubit, two-layer RY/RZ–CNOT circuit supplies expectations of the 1,788 nonidentity Pauli strings with weight at most three. An encoder maps each removed expert's calibration mean to observable coefficients; experts with similar mean directions share one of four output projections. The resulting static biases are initialized at the calibration means and trained together with the router for 4,096 updates. Inference uses the exported static bias vectors.

## Repository layout

| Path | Purpose |
| --- | --- |
| `moec/quantum/` | Shared PQC circuits, Pauli observables, expert encoding, and grouped projection |
| `moec/glm47/` | GLM packed-expert calibration, pruning, replacement, checkpoint, and evaluation |
| `moec/moonlight/` | Moonlight expert calibration and replacement |
| `experiments/paper/prepare.py` | Pinned C4, WikiText-2, PIQA, BoolQ, ARC-Challenge, and HellaSwag preparation |
| `experiments/paper/prepare_advanced.py` | Pinned C-Eval and MMLU preparation |
| `experiments/paper/recover.py` | Recovery, ablations, evaluation, and static-bias export |
| `experiments/paper/run.py`, `queue.json` | Evaluation helpers, multi-job queue, and progress report |
| `assets/paper_method/` | Method-diagram source |

## Setup

Use separate Python environments for the two models. Install `requirements.txt` for GLM and `requirements-moonlight.txt` for Moonlight. Dataset preparation needs `pyarrow` and `huggingface_hub`; the diagram scripts need `matplotlib` and `Pillow`.

Copy `config.example.json` to `config.json` and set the local model paths. Relative paths are resolved from the repository root. The experiment scripts also accept `MOEC_GLM_MODEL`, `MOEC_MOON_MODEL`, `MOEC_CEVAL_DIR`, `MOEC_MMLU_DIR`, `MOEC_GLM_PYTHON`, and `MOEC_MOON_PYTHON` environment variables. `config.json` is ignored by Git.

From the repository root, prepare the datasets and question prompts:

```bash
cd experiments/paper
python prepare.py
python prepare_advanced.py
python run.py questions
```

Calibrate each unpruned model before pruning. The two calibration passes estimate the expert-selection scores and output means on disjoint C4 text blocks:

```bash
python recover.py calibrate --model glm
python recover.py calibrate --model moon
```

Run the four primary recovery configurations:

```bash
python recover.py fit --model glm --k 24 --arm full
python recover.py fit --model glm --k 32 --arm full
python recover.py fit --model moon --k 24 --arm full
python recover.py fit --model moon --k 32 --arm full
```

The GLM ablations use `--arm direct`, `grouped`, `observable`, `classical`, or `random`. Use `--router frozen` for the frozen-router controls; the default jointly updates the router. `--arm mean` evaluates the calibration-mean replacement without recovery updates. For Moonlight comparisons, use `--arm step`, `reap`, or `man`.

Each run writes task metrics, training metadata, and exported bias tables beneath `experiments/paper/results/`. GLM runs also export a compact overlay containing retained expert weights, router weights, and materialized static biases. To execute `queue.json` across visible GPUs and write a status table, run `python run.py supervise`; `python run.py report` only refreshes that table. The queue includes all listed configurations, so select a subset in `queue.json` when running a smaller experiment.

To load a GLM overlay for inference or evaluation, use `moec.glm47.checkpoint.load_step_overlay` after loading the base model. The `moec.glm47.cli` command also accepts `--overlay-dir` for its evaluation and performance subcommands.

## Evaluation protocol

The six-task mean averages PIQA, BoolQ, ARC-Challenge, HellaSwag, C-Eval, and MMLU accuracy. The code also measures C4 and WikiText-2 perplexity. Data preparation pins the dataset revisions and stores the C4 split manifest locally. Recovery uses 2,048 training blocks of 2,048 tokens for two epochs, with a disjoint 1,024-document monitor and checkpoint selection by monitor loss. The GLM grouped/observable and classical/random controls are implemented in `recover.py`; circuit and optimizer settings are specified there.

## Quick verification

```bash
python -m pytest -q tests/test_paper_runtime.py
```

The test checks the CNOT circuit, 1,788-term Pauli basis, and zero initial generator offset.
