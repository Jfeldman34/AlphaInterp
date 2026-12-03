# core_swap

## `af3_swap.py`

**infra** — magnitude/direction hybrid injection hook

magnitude/direction swap at checkpoint B (CAUSAL covariation test). Exp 4 showed shuffling the MSA rotates the DIRECTION of the module's write (77% of the change) while mostly preserving its MAGNITUDE, and that this degrades the fold. That is correlational. This hook makes it causal by folding hybrid states that cross the two components.

## Outputs

- `../../results/core_swap/swap_list.txt`

Regenerate by running the script above from `scripts_for_exploration/`; paths are absolute.
