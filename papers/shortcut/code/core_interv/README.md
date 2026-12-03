# core_interv

## `af3_interventions.py`

**infra** — general pair-injection hook

causal interventions on the pair representation at B. HOW IT WORKS ------------ evoformer.py records checkpoint_b_pair and then passes pair_activations STRAIGHT into pairformer_stack with nothing in between, so replacing the tensor at that point is exactly equivalent to replacing what enters the 48-block trunk. A hook there calls apply() below; everything downstream -- all 48 blocks and the diffusion module -- then responds to the modified representation, and is captured by the extraction machinery that already exists.

Regenerate by running the script above from `scripts_for_exploration/`; paths are absolute.
