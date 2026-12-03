#!/bin/bash
# run_anchors.sh -- how FEW anchors are sufficient, which, and do disjoint
#                   sufficient sets converge to the SAME fold and the SAME
#                   representation?  Generalized to a LIST of proteins.
#
# WHAT THIS TESTS
#   Inject Delta = B_MSA - B_noMSA (the MSA's entire contribution to the pair
#   representation) back into a no-MSA run, at selected residues/pairs, and
#   watch the structure recover. The prior sweep on 7DBU established:
#     - contacts and conserved are the informative rules; coevolving/delta/early
#       are not. So this generalized version runs ONLY contacts, conserved, and
#       random (the mandatory control). ~1/4 the runs per protein.
#     - disjoint anchor sets each recover the fold and assemble the SAME regions.
#   The open question this scales up to answer: is that convergence a biophysical
#   basin (Shakhnovich) or memorized weights being unlocked (Skolnick)? The
#   discriminator is the Novel vs Similar cohort -- memorization should converge
#   harder for Similar. Every run is tagged with its cohort for that comparison.
#
# WHAT IT DOES PER PROTEIN
#   0. setup   ensure the full-MSA and no-MSA base runs exist (the endpoints and
#              the source of Delta). Skipped if already present.
#   1. sweep   contacts/conserved/random at N = 1 5 10 20 40 (residue level),
#              several seeds for the convergence question.
#   2. (scoring and representation convergence are separate: score_anchors.py)
#
# USAGE
#   bash run_anchors.sh 7DBU                 # one protein
#   bash run_anchors.sh 7DBU 1ABC 2XYZ       # several
#   bash run_anchors.sh --list proteins.txt  # a file, one ID per line
#   bash run_anchors.sh --list novel.txt --cohort novel
#   env knobs:  NS="1 5 10 20 40"  RULES="contacts conserved random"
#               SEEDS="0 1 2"  SETS="1 2 3 4"  DO_SETUP=1  DO_INTERP=0
#
# Everything is resumable: a run whose output dir exists is skipped, so this can
# be re-invoked and will only do missing work. Safe to scale to 200 proteins.

set -u

# ----------------------------------------------------------------- args
COHORT="novel"
PROTS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --list)   shift; mapfile -t _f < "$1"; PROTS+=("${_f[@]}");;
    --cohort) shift; COHORT="$1";;
    *)        PROTS+=("$1");;
  esac
  shift
done
# NOTE: no default protein here. An empty list is expanded to the whole cohort
# below, AFTER $REPS is known (it depends on $COHORT, unset at this point).

# ----------------------------------------------------------------- config
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$(python3 "$CODE/_paths.py" --cohort "$COHORT")"
AF3=$AF3_DIR
I=$ANCHORS_DIR/$COHORT      # cohort-separated output: anchors/novel, anchors/similar

# cohort selects which reps + experimental dir to use, so novel and similar
# proteins can be swept in the same command set without editing paths. Each path
# can be overridden from the environment (COHORT_REPS/COHORT_EXP/COHORT_DIFF) so
# a new cohort like sabmark can be pointed anywhere without editing this file.
case "$COHORT" in
  novel)
    REPS=${COHORT_REPS_OVERRIDE:-$REPS}
    EXP=${COHORT_EXP_OVERRIDE:-$EXP}
    DIFF=${COHORT_DIFF_OVERRIDE:-$DIFF}
    ;;
  similar)
    REPS=${COHORT_REPS_OVERRIDE:-$REPS}
    EXP=${COHORT_EXP_OVERRIDE:-$EXP}
    DIFF=${COHORT_DIFF_OVERRIDE:-$DIFF}
    ;;
  sabmark)
    # default guessed layout; override any of these via COHORT_*_OVERRIDE
    REPS=${COHORT_REPS_OVERRIDE:-$REPS}
    EXP=${COHORT_EXP_OVERRIDE:-$EXP}
    DIFF=${COHORT_DIFF_OVERRIDE:-$DIFF}
    ;;
  *) echo "unknown cohort $COHORT (use novel|similar|sabmark)"; exit 1;;
esac
mkdir -p "$I"

if [ ! -d "$REPS" ]; then
  echo "!! cohort '$COHORT' reps dir does not exist: $REPS"
  echo "   set COHORT_REPS_OVERRIDE (and _EXP_/_DIFF_) to the real paths."
  exit 1
fi

# No proteins given -> run the ENTIRE cohort: every protein that has a no-MSA
# base run under $REPS/_nomsa (those are the only ones the sweep can inject
# into). $REPS is finally defined here, so the glob resolves correctly.
if [ ${#PROTS[@]} -eq 0 ]; then
  mapfile -t PROTS < <(ls -d "$REPS"/_nomsa/*/ 2>/dev/null | xargs -n1 basename)
  echo "no proteins given; expanded cohort '$COHORT' to ${#PROTS[@]} proteins"
fi
if [ ${#PROTS[@]} -eq 0 ]; then
  echo "!! cohort '$COHORT' has no _nomsa base runs under $REPS/_nomsa"
  echo "   run the base extraction (full-MSA and no-MSA prediction) first,"
  echo "   or pass proteins explicitly / via --list."
  exit 1
fi

# sweep shape -- overridable from the environment
NS="${NS:-10 20 40}"              # absolute anchor counts
PCTS="${PCTS:-5 10 20}"          # counts as PERCENT of length. Overlaps N on
                                 # purpose: at L~200, 20%==40, and the agreement
                                 # is a consistency check. Percent makes proteins
                                 # of different length comparable; absolute N is
                                 # the "ten residues fold it" headline. Keep both.
RULES="${RULES:-contacts conserved random}"
SETS="${SETS:-1 2 3 4}"          # disjoint equal-size sets = which-ones
CONV_N="${CONV_N:-40}"           # disjoint-set test, absolute count
CONV_PCT="${CONV_PCT:-20}"       # disjoint-set test, percent count
DO_SETUP="${DO_SETUP:-0}"        # OFF: the fully-recycled MSA/noMSA references
                                 # already exist in the reps dir. Regenerating
                                 # them here would use AF3_NUM_RECYCLES=0 and
                                 # produce a STRUCTURALLY BROKEN reference (valid
                                 # rep, unfolded structure, TM ~0.4). Only turn
                                 # this on for a protein with no reps-dir model.
DO_INTERP="${DO_INTERP:-0}"      # interpolation sweep off by default now

export AF3_PAIR_HOOK=af3_anchors.apply
export PYTHONPATH=$CODE/core_anchor:$CODE:${PYTHONPATH:-}
export AF3_REPS_MSA=$REPS AF3_REPS_NOMSA=$REPS/_nomsa
export AF3_EXP_DIR=$EXP
export AF3_DIFFUSED_DIR=$DIFF
export AF3_NUM_RECYCLES=0
export AF3_ANC_CKPT=b18
export AF3_SAVE_INTERMEDIATES=1   # save CN reps so convergence can be measured

# ---- concurrency ------------------------------------------------------------
# Multiple sbatch jobs may run this script at once. Work is claimed per CELL via
# an atomic mkdir lock on SHARED storage (the anchors dir), so jobs never fold
# the same cell twice. /tmp is node-local and cannot be used for this.
JOBTAG=${SLURM_JOB_ID:-manual$$}
LOCKDIR=${LOCKDIR:-$I/.locks}
STALE_MIN=${STALE_MIN:-240}    # reclaim a lock held this long (dead job)
mkdir -p "$LOCKDIR"
echo "concurrency: JOBTAG=$JOBTAG LOCKDIR=$LOCKDIR stale=${STALE_MIN}min"

cd $AF3 || exit 1

# ----------------------------------------------------------------- per protein
run_one () {
  local PROT=$1
  echo
  echo "############################################################"
  echo "# $PROT  (cohort $COHORT)"
  echo "############################################################"

  # reps must exist; if not, this protein has not been through the base
  # extraction pipeline yet and we cannot inject Delta for it
  if [ ! -f "$REPS/_nomsa/$PROT/${PROT}_data.json" ]; then
    echo "!! no no-MSA data.json for $PROT under $REPS/_nomsa -- run the base"
    echo "   extraction (full-MSA and no-MSA prediction) first. Skipping."
    return
  fi

  export AF3_PROTEIN=$PROT AF3_ONLY_PROTEIN=$PROT
  # Feature dir is per-JOB as well as per-protein: two concurrent jobs landing
  # on the same node would otherwise share /tmp/anc_feats_$PROT and clobber
  # each other's data.json and jax cache.
  local FEAT=/tmp/anc_feats_${JOBTAG}_$PROT
  mkdir -p $FEAT/$PROT
  cp $REPS/_nomsa/$PROT/${PROT}_data.json $FEAT/$PROT/ || return
  export AF3_FEATURE_DIR=$FEAT/

  anc () {           # anc <tag> <env...>
    local tag=$1; shift
    local out=$I/${PROT}_$tag
    local lock=$LOCKDIR/${PROT}_${tag}.lock

    # already finished by anyone?
    if [ -d "$out/$PROT" ] || [ -d "${out}_nomsa/$PROT" ]; then
      echo "== $PROT $tag: done"; return
    fi

    # CLAIM THE CELL. mkdir is atomic on POSIX and on Lustre/NFS, and unlike
    # flock it needs no filesystem lock support -- if the dir is created we own
    # the cell, if it already exists another job has it. The unit is the CELL
    # (protein+tag), not the protein: one protein has ~33 cells and jobs must be
    # able to work on different cells of the same protein concurrently.
    if ! mkdir "$lock" 2>/dev/null; then
      # Stale lock from a job that died? Reclaim after STALE_MIN minutes -- but
      # ATOMICALLY. Simply touching the stale lock is racy: every job that sees
      # it stale proceeds, and they all fold the same cell (measured: 4 of 6
      # concurrent jobs did). Instead, rename it: `mv` of a directory succeeds
      # for exactly one caller, the rest get ENOENT. The winner then re-creates
      # the lock; if some third job created it first, our mkdir fails and we
      # correctly stand down.
      if [ -n "$(find "$lock" -maxdepth 0 -mmin +${STALE_MIN} 2>/dev/null)" ]; then
        local steal="${lock}.steal.${JOBTAG}.$$"
        if mv "$lock" "$steal" 2>/dev/null; then
          rm -rf "$steal"
          if mkdir "$lock" 2>/dev/null; then
            echo "== $PROT $tag: stale lock (> ${STALE_MIN} min), reclaimed"
          else
            echo "== $PROT $tag: lost reclaim race, skipping"; return
          fi
        else
          echo "== $PROT $tag: another job reclaimed it, skipping"; return
        fi
      else
        echo "== $PROT $tag: claimed by another job, skipping"; return
      fi
    fi
    # VERIFY AFTER ACQUIRE. The staleness test and the steal are not atomic with
    # each other: a job that read the lock as stale can, moments later, rename
    # away the FRESH lock a winner just created, and both then fold. Measured:
    # 3 of 8 jobs folded the same stale cell. Writing an owner marker and
    # re-reading it after a pause closes that: whoever wrote last owns the cell,
    # everyone else sees a mismatch and stands down. Exactly one proceeds.
    echo "$JOBTAG" > "$lock/owner" 2>/dev/null || true
    sleep 2
    if [ "$(cat "$lock/owner" 2>/dev/null)" != "$JOBTAG" ]; then
      echo "== $PROT $tag: lost ownership after acquire, skipping"; return
    fi

    echo "== $PROT $tag"
    env "$@" AF3_OUTPUT_DIR=$out python run_af3_on_features.py 2>&1 \
      | grep -E "\[anchor\]|Fold job|Error running" || true

    # Release ONLY if the cell did not produce a model, so a failed cell can be
    # retried later. Releasing after SUCCESS opens a race: between the rmdir and
    # the output dir becoming visible, another job can re-claim and re-fold the
    # same cell. Keeping the lock on success closes that window -- a finished
    # cell never needs retrying, and the leftover lock dir is harmless.
    if [ -d "$out/$PROT" ] || [ -d "${out}_nomsa/$PROT" ]; then
      :                                   # success: keep the lock
    else
      rmdir "$lock" 2>/dev/null || rm -rf "$lock" 2>/dev/null || true
    fi
  }

  # ---- 0. setup: base endpoints -----------------------------------------
  # the full-MSA and no-MSA reference runs are the two endpoints and the source
  # of Delta. They live under interventions/. Produce them if missing.
  if [ "$DO_SETUP" = "1" ]; then
    local INTERV=$INTERVENTIONS_DIR
    # no-MSA endpoint: same features, empty MSA, no injection
    if [ ! -d "$INTERV/${PROT}_a0_nomsa/$PROT" ]; then
      echo "== $PROT setup: no-MSA endpoint"
      env AF3_EMPTY_MSA=1 AF3_PAIR_HOOK="" AF3_OUTPUT_DIR=$INTERV/${PROT}_a0_nomsa \
        python run_af3_on_features.py 2>&1 | grep -E "Fold job|Error running" || true
    fi
    # full-MSA endpoint: reuse the pre-extracted MSA reps as the reference. If a
    # dedicated msa reference run is wanted, it is produced here with the MSA on.
    if [ ! -d "$INTERV/${PROT}_msa/$PROT" ]; then
      echo "== $PROT setup: full-MSA endpoint"
      env AF3_EMPTY_MSA=0 AF3_PAIR_HOOK="" AF3_OUTPUT_DIR=$INTERV/${PROT}_msa \
        python run_af3_on_features.py 2>&1 | grep -E "Fold job|Error running" || true
    fi
  fi

  # ---- 1. sweep: contacts / conserved / random --------------------------
  # anchors are ADDED to a no-MSA run
  for n in $NS; do
    for rule in $RULES; do
      anc "res_${rule}_$n" AF3_EMPTY_MSA=1 \
          AF3_ANC_LEVEL=residue AF3_ANC_RULE=$rule AF3_ANC_N=$n
    done
  done
  # same sweep by fraction of length; af3_anchors.py resolves AF3_ANC_PCT to
  # round(pct/100*L) and prints the resolved n.
  for p in $PCTS; do
    for rule in $RULES; do
      anc "res_${rule}_p$p" AF3_EMPTY_MSA=1 \
          AF3_ANC_LEVEL=residue AF3_ANC_RULE=$rule AF3_ANC_PCT=$p
    done
  done

  # ---- convergence core: same size, different sets AND different seeds ----
  # this is the block the representation-convergence analysis consumes. Several
  # DIFFERENT sufficient sets of the same size: do they land at the same fold
  # and the same CN representation?
  # Disjoint sets at N=40 and 20% -- NOT N=10, where contacts has not separated
  # from random and convergence cannot distinguish "each set sufficient" from
  # "every set weak". Seed rows removed: deterministic rules pick the same
  # residues for any seed, so those measured run-to-run identity, not diversity.
  # Disjointness itself is enforced in af3_anchors.py (fixed pool permutation
  # sliced by setid), so set1-4 share no residues.
  for rule in contacts conserved; do
    for s in $SETS; do
      anc "conv_${rule}_n${CONV_N}_set$s" AF3_EMPTY_MSA=1 \
          AF3_ANC_LEVEL=residue AF3_ANC_RULE=$rule AF3_ANC_N=$CONV_N AF3_ANC_SETID=$s
      anc "conv_${rule}_p${CONV_PCT}_set$s" AF3_EMPTY_MSA=1 \
          AF3_ANC_LEVEL=residue AF3_ANC_RULE=$rule AF3_ANC_PCT=$CONV_PCT AF3_ANC_SETID=$s
    done
  done

  # ---- optional interpolation (off by default) --------------------------
  if [ "$DO_INTERP" = "1" ]; then
    for a in 0.30 0.40 0.50 0.60 0.70; do
      anc "interp_$a" AF3_EMPTY_MSA=1 \
          AF3_ANC_LEVEL=residue AF3_ANC_RULE=random AF3_ANC_N=200 AF3_ANC_ALPHA=$a
    done
  fi
}

for P in "${PROTS[@]}"; do
  [ -n "$P" ] && run_one "$P"
done

echo
echo "score + representation convergence with:"
echo "  python3 $CODE/core_anchor/score_anchors.py ${PROTS[*]} --cohort $COHORT"
echo "  python3 $CODE/core_anchor/score_anchors.py ${PROTS[*]} --cohort $COHORT --reps"