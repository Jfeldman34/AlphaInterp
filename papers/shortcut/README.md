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

## Configuration

No path appears in any script. `configs/alphafold.yaml` holds the model, the
databases and the AlphaFold 3 checkout; `configs/shortcut.yaml` holds this
paper's inputs and outputs, cohort by cohort. Copy the tracked
`.example.yaml` of each and fill it in. `code/_paths.py` resolves both, and
merges them with the second winning, so a shell driver and a Python script
read the same values.

## Cohorts

The targets are drawn from the PDB by `utils/sample_pbds.py`, which reads
candidate id lists from `PDB_CATEGORY_DIR` — one list per category, named
`multimers_novel`, `multimers_similar`, `monomers_novel` and
`monomers_similar` — and keeps entries that are 100 to 800 residues, solved by
X-ray crystallography at 4.5 angstroms or better, and of the right chain count
for the category. It samples 500 per category and writes a reserve list, since
a chain count from the API is provisional until the CIF is parsed at download
time.

Those candidate lists are data, not code, so they are not in this repository.
