# AlphaFold 3, instrumented

`alphafold3/` is a copy of [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3)
at commit `5f7eb57` (6 March 2026), modified to expose and intervene on the
model's internal representations.

The repository's first commit is that upstream tree, unchanged. The second commit
adds every modification described below, so `git show` on that commit shows
exactly how this copy differs from AlphaFold 3.

Model parameters are not included; obtain them from DeepMind under their terms.
Install as upstream describes, including the step that builds the chemical
component dictionary — the generated `.pickle` files are not tracked. This
directory is distributed under AlphaFold 3's licence, kept alongside it.

## Why it was modified

*A Shortcut to Structure in AlphaFold 3* asks where in the forward pass the
model turns a multiple sequence alignment into a fold. Answering that needs two
things stock AlphaFold 3 does not offer: reading the representations it builds
partway through a prediction, and replacing them before the computation
continues. The modifications add both, together with two controls over how the
forward pass runs. The architecture, the weights, and the computation of an
ordinary prediction are unchanged; the hooks only save or substitute
representations at fixed points.

## What the changes do

**Saving internal representations** (`--save_intermediates`). Writes the
representations at each checkpoint used in the Shortcut paper:

| checkpoint | where in the forward pass |
|---|---|
| A | after sequence initialization, before the MSA module |
| B | immediately after the MSA module, before the Pairformer |
| blocks 0–47 | after each block of the first Pairformer pass, with the pair-attention biases of both triangle-attention layers |
| C1 | after the first complete Pairformer pass |
| CN | after the final pass, with the output of every recycle in between |

It also records a convergence trace: how far the pair representation moves from
one recycle to the next. Everything is written as float16 to
`seed-<N>_embeddings/<name>_seed-<N>_intermediates.npz`. These are the inputs to
the contact and distance probes, the representational trajectories, and the
MSA-module decomposition.

**Replacing the pair representation at checkpoint B** (`AF3_PAIR_HOOK`). Set to
a Python function named as `module.function`. It receives the pair
representation at checkpoint B and the input batch, and returns the
representation that enters the Pairformer in its place. Inactive unless set.
This one entry point carries every causal experiment in the Shortcut paper:
activation patching, anchor injection, replay of the MSA module's write, and
the magnitude–direction swaps. The hook functions themselves live with that
paper's code.

**A single pass through the trunk** (`--num_recycles 0`). Upstream requires at
least one recycle. Zero is now allowed and gives one pass, since AlphaFold 3
runs `num_recycles + 1` iterations. An intervention at checkpoint B is computed
from the first pass, and recycling would add it again to representations that
have already moved, diluting it. Both papers use a single pass.

**Diffusing from a saved representation.** The model can skip the trunk and
pass a supplied pair and single representation straight to the unmodified
diffusion module, via the `diffuse_reps` argument of the model's call. This
produces the intermediate diffusion readouts: the structure the diffusion module
can make from the representation at a given block. Those structures are readouts
of the information available at that point, not optimized predictions or
physical folding intermediates.

## Caveats

- The per-block buffers are built inside the network on every run;
  `--save_intermediates` only controls whether they are written out. Expect
  more GPU memory than stock AlphaFold 3, growing with the square of the
  sequence length.
- The released model's 48 Pairformer blocks and 4 attention heads are assumed.

## Running: `run_af3_on_features.py`

Folds every target in a directory of AlphaFold 3 input JSONs whose data pipeline
has already been run. For each target it clears templates, optionally clears
the alignment, and folds with one diffusion sample, saving the intermediates and
the distogram. Several jobs can share one directory: each claims a target before
folding it, and targets already folded are skipped.

Settings are read from `configs/alphafold.yaml` at the repository root (copy
`configs/alphafold.example.yaml`). An environment variable overrides the file
for a single run.

| setting | environment variable | |
|---|---|---|
| `model_dir` | `AF3_MODEL_DIR` | required |
| `feature_dir` | `AF3_FEATURE_DIR` | required: one subdirectory per target |
| `output_dir` | `AF3_OUTPUT_DIR` | required |
| `db_dir` | `AF3_DB_DIR` | optional; only the data pipeline uses it |
| — | `AF3_EMPTY_MSA=1` | fold without an alignment: the MSA is cleared, leaving the query alone, and `_nomsa` is appended to the output directory |
| — | `AF3_NUM_RECYCLES` | default 0 |
| — | `AF3_ONLY_PROTEIN` | fold only targets whose directory name contains this |
| — | `AF3_PAIR_HOOK` | the checkpoint-B replacement described above |
| — | `AF3_CONFIG` | use a different config file |

```bash
AF3_FEATURE_DIR=/data/features AF3_OUTPUT_DIR=/data/structures \
    python third_party/alphafold3/run_af3_on_features.py
```
