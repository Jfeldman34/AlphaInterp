# core_msa

## `af3_msa.py`

**infra** — MSA column/row manipulation

causal manipulation of the MSA itself. WHY THIS IS DIFFERENT FROM THE ANCHOR WORK ------------------------------------------ af3_anchors.py edits the pair representation at checkpoint B. It answers "what does the trunk do with the MSA's contribution once it exists". It cannot answer "what in the alignment produced that contribution", because by checkpoint B the alignment has already been read.

## `run_msa.sh`

**infra** — MSA manipulation driver

causal MSA manipulation, anchor-informed edition. WHAT CHANGED FROM THE FIRST DRAFT, AND WHY The AlphaInterp paper already established (Fig 4) that COLUMN SHUFFLING is harmless to ~40% and ROW SUBSAMPLING is harmless past 99%. Re-running those would re-derive a published result. They are cut.

Regenerate by running the script above from `scripts_for_exploration/`; paths are absolute.
