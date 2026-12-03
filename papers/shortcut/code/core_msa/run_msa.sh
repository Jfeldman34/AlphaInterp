#!/bin/bash
# run_msa.sh -- causal MSA manipulation, anchor-informed edition.
#
# WHAT CHANGED FROM THE FIRST DRAFT, AND WHY
#   The AlphaInterp paper already established (Fig 4) that COLUMN SHUFFLING is
#   harmless to ~40% and ROW SUBSAMPLING is harmless past 99%. Re-running those
#   would re-derive a published result. They are cut.
#
#   The anchor sweep then showed, at residue resolution:
#     - contacts is the most efficient anchor rule (TM 0.54 at N=5)
#     - conserved/early are THRESHOLD rules (dead <10, strong >=10)
#     - the rules pick almost DISJOINT residues (conserved vs contacts
#       Jaccard 0.11-0.14) that each recover the fold -> the MSA contribution
#       is delocalized, not a nucleus
#     - SYNTHETIC anchors (c_hat, no MSA values) do nothing: the real pairwise
#       values matter, not merely which residues touch
#
#   Injection adds the MSA's contribution back. This script does the DUAL: it
#   REMOVES the contribution at chosen columns by editing the alignment, then
#   lets AF3 run untouched. Two lesions the paper never applied:
#     GAP      turn a column to '-' in every homolog: delete its information
#              entirely (shuffling only destroyed coupling; gap destroys the
#              marginal too)
#     MUTATE   force the column (and optionally the query) to a fixed residue:
#              the in-silico gating-residue experiment
#
# THE TWO QUESTIONS
#   1. With only 10 sequences (which we know suffice), does gapping the
#      conserved or the contact columns break the fold -- and are the two
#      lesions again disjoint in effect, matching the disjoint anchor sets?
#   2. Does a directional core mutation (-> S, -> E), in homologs vs in the
#      query itself, move the structure the way the gating-residue story
#      predicts?
#
# REFERENCE POINTS (7DBU, single pass, no recycles)
#   no MSA          TM 0.367
#   full MSA        TM 0.950   (ctrl must land here or the harness is wrong)
#
# usage:  bash run_msa.sh [PROTEIN] [STAGE]
#         STAGE in: all core scan   (default core)

set -u
PROT="${1:-7DBU}"
STAGE="${2:-core}"

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$(python3 "$CODE/_paths.py" --cohort novel)"   # REPS, EXP, DIFF, ...
AF3=$AF3_DIR
I=$MSA_MANIP_DIR
FEAT=${TMPDIR:-/tmp}/msa_feats_$PROT

mkdir -p "$I" "$FEAT"

export PYTHONPATH=$CODE/core_msa:$CODE:${PYTHONPATH:-}
export AF3_PROTEIN=$PROT AF3_ONLY_PROTEIN=$PROT
export AF3_REPS_MSA=$REPS AF3_REPS_NOMSA=$REPS/_nomsa
export AF3_EXP_DIR=$EXP
export AF3_DIFFUSED_DIR=$DIFF
export AF3_NUM_RECYCLES=0
# the alignment IS the intervention: not an empty-MSA run, no pair hook
unset AF3_EMPTY_MSA AF3_PAIR_HOOK 2>/dev/null || true
export AF3_SAVE_INTERMEDIATES=1   # so score_msa.py can read the pair rep

cd "$AF3" || exit 1

# msa <tag> <af3_msa.py args...>
msa () {
  local tag=$1; shift
  local out=$I/${PROT}_$tag
  local fd=$FEAT/$tag
  if [ -d "$out/$PROT" ]; then echo "== $tag: done"; return; fi
  echo "== $tag"
  rm -rf "$fd"; mkdir -p "$fd"
  python3 "$CODE/core_msa/af3_msa.py" "$PROT" --out "$fd" "$@" \
    || { echo "!! build failed: $tag"; return; }
  AF3_FEATURE_DIR=$fd/ AF3_OUTPUT_DIR=$out \
    python run_af3_on_features.py 2>&1 \
    | grep -E "\[msa\]|Fold job|Error running" || true
}

# ---------------------------------------------------------------- 1. control
# reparsed full MSA. MUST land near TM 0.950 or nothing else is interpretable
# (the parser drops insertion columns, so ctrl != the original run bit-for-bit).
msa ctrl --op ctrl

# depth-10 baseline: 10 random sequences, no column op. This is the OTHER
# reference the gap-after-subsample arm is measured against -- if depth-10 alone
# already folds, then any damage from gapping within it is attributable to the
# gapped columns, not to the shallow depth.
msa depth10 --op ctrl --depth 10

if [ "$STAGE" = "scan" ]; then
  # per-position single-column gap profile, full MSA base. One run per 4th real
  # column. Directly comparable to the per-residue diffusion-order profile.
  SD=$FEAT/scan_gap
  rm -rf "$SD"
  python3 "$CODE/core_msa/af3_msa.py" "$PROT" --op gap --scan 4 --out "$SD" || exit 1
  for d in "$SD"/scan_gap_*; do
    j=$(basename "$d" | sed 's/.*_//')
    out=$I/${PROT}_scan_gap_$j
    [ -d "$out/$PROT" ] && { echo "== scan $j: done"; continue; }
    echo "== scan $j"
    AF3_FEATURE_DIR=$d/ AF3_OUTPUT_DIR=$out \
      python run_af3_on_features.py 2>&1 | grep -E "Fold job|Error running" || true
  done
  echo; echo "score with: python3 $CODE/core_msa/score_msa.py $PROT --scan"
  exit 0
fi

# ============================================================================
# 2. GAP IMPORTANT COLUMNS  -- the core experiment
#    two rules that mattered in the anchor sweep: conserved and contacts.
#    two bases: full MSA, and 10-sequence subsample.
#    the anchor result predicts these two lesions are DISJOINT in effect.
# ============================================================================
for rule in conserved contacts; do
  for n in 1 3 5 10 20; do
    # full-MSA base
    msa gap_${rule}_$n           --op gap --rule $rule --n $n
    # depth-10 base: gap the same class of column out of only 10 sequences
    msa gap_${rule}_${n}_d10     --op gap --rule $rule --n $n --depth 10
  done
done

# controls for the gap arm: random columns, several seeds, both bases.
# without this, "gapping conserved hurts" has no baseline to beat.
for s in 1 2 3; do
  for n in 5 20; do
    msa gap_random_${n}_s$s      --op gap --rule random --n $n --seed $s
    msa gap_random_${n}_s${s}_d10 --op gap --rule random --n $n --seed $s --depth 10
  done
done

# exposed columns as the anti-control: same count, opposite structural class.
# if gapping buried/contact columns hurts but gapping exposed ones does not,
# the lesion is structural, not generic.
for n in 5 20; do
  msa gap_exposed_$n           --op gap --rule exposed --n $n
  msa gap_exposed_${n}_d10     --op gap --rule exposed --n $n --depth 10
done

# which ones vs how many: 4 different sets of 5 conserved columns, top-20 pool
for s in 1 2 3 4; do
  msa gap_set${s}_conserved5   --op gap --rule conserved --n 5 --setid $s
done

# ============================================================================
# 3. DIRECTIONAL MUTATION  -- the gating-residue arm
#    core = conserved AND hydrophobic AND buried. -> S unburies; -> E is the
#    harsh charge flip (KaiB L64E, RfaH L142S). --mutate-query changes the
#    actual target, not just homologs: that is the real in-silico point mutation.
# ============================================================================
for n in 1 3 5; do
  msa mutS_core_$n     --op mutate --rule core --n $n --to S
  msa mutE_core_$n     --op mutate --rule core --n $n --map charge --to E
  msa mutSq_core_$n    --op mutate --rule core --n $n --to S --mutate-query
  msa mutEq_core_$n    --op mutate --rule core --n $n --to E --mutate-query
done

# class swaps: strip the core, or manufacture one at exposed positions
for n in 5 20; do
  msa swap_polarize_$n     --op swap --map polarize     --rule core    --n $n
  msa swap_hydrophobize_$n --op swap --map hydrophobize --rule exposed --n $n
done

echo
echo "score with:"
echo "  python3 $CODE/core_msa/score_msa.py $PROT"
echo
echo "per-position gap profile (only if the block-2 gaps did real damage):"
echo "  bash $CODE/core_msa/run_msa.sh $PROT scan"