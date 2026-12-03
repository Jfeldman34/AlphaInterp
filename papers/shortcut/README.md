# A Shortcut to Structure in AlphaFold 3

The interventions the paper rests on. Each one works through the modified
AlphaFold 3 in `third_party/alphafold3`, whose hooks are documented in
`third_party/README.md`.

What is here is machinery, not analysis: the code that produces and manipulates
the model's internal representations. The scripts that turned those outputs into
the paper's tables and figures are not included.

## code/

| directory | what it does |
|---|---|
| `core_interv/` | the general pair-injection hook: replaces the pair representation at checkpoint B with one supplied from another run |
| `core_anchor/` | anchor injection — restores the MSA-enriched representation at selected residue pairs only — with the sweep driver and OST scoring of the result |
| `core_msa/` | manipulates the alignment itself: column and row shuffling, subsetting, substitution |
| `core_swap/` | builds the magnitude–direction hybrids and injects them, the experiment separating which part of the module's write determines the fold |
| `diffusion/` | generates structures from saved intermediate representations by passing them to the unmodified diffusion module |
| `transplant/` | writes one protein's alignment onto another's columns through their structural alignment, with the coverage-matched control and the register-shift, scramble and collage ablations |

## Running an intervention

Fold the targets once with `--save_intermediates` through
`third_party/alphafold3/run_af3_on_features.py`, generating alignments first
with `utils/gen_features.py` if they do not exist. That writes the pair and
single representations at checkpoints A, B, C1 and CN and after each of the 48
Pairformer blocks.

Then refold with `AF3_PAIR_HOOK` set to the hook function of the experiment,
named as `module.function`. The hook receives the pair representation at
checkpoint B and returns what should enter the Pairformer in its place, so the
saved representations from the first pass are the material the second pass
intervenes with.

Paths and settings come from `configs/alphafold.yaml`.
