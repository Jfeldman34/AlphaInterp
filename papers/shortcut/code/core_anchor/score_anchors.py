#!/usr/bin/env python3
"""
score_anchors.py -- score the anchor sufficiency sweep, and measure whether
disjoint sufficient anchor sets converge to the SAME fold and the SAME
representation. Generalized to a LIST of proteins and both cohorts.

lDDT and TM-score come from OpenStructure. If `ost` is not on PATH, each call
is wrapped in the apptainer container named by `ost.sif` in
configs/shortcut.yaml, binding `ost.bind` and `ost.local_bin`.

Every run starts from NO MSA and adds anchors back, so higher is better:

    recovery = (TM - TM_noMSA) / (TM_MSA - TM_noMSA)
    0.0 = no better than no MSA;  1.0 = as good as the full alignment

USAGE
    score_anchors.py 7DBU                    one protein, structural scores
    score_anchors.py 7DBU 1ABC --cohort novel
    score_anchors.py --list novel.txt --cohort novel
    score_anchors.py 7DBU --reps             representation convergence too
    score_anchors.py 7DBU --csv out.csv      per-run table for downstream stats

STRUCTURAL SCORING answers "did the fold recover".
REPRESENTATION CONVERGENCE (--reps) answers the deeper question: do the CN pair
representations produced by DIFFERENT sufficient anchor sets (different sets,
different seeds) land in the same place? If they do, the anchors are not just
recovering a structure, they are driving the trunk to a common internal state --
a basin. Whether that basin is biophysical (Shakhnovich) or a memorized fold
being unlocked (Skolnick) is not settled by convergence alone; the discriminator
is the Novel vs Similar cohort, so scores are reported per cohort.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _paths

A = _paths.get("anchors_dir", "ANCHORS_DIR")  # per-cohort dir in _adir()


def _adir(cohort):
    """anchor output dir for a cohort: anchors/<cohort>. Falls back to the flat
    anchors/ dir if the cohort subdir does not exist, so old runs still score."""
    d = os.path.join(A, cohort)
    return d if os.path.isdir(d) else A

INTERV = _paths.get("interventions_dir", "INTERVENTIONS_DIR")
CACHE = os.path.join(A, "ost_scores")

COHORT_EXP = {
    "novel": _paths.cohort("novel", "exp", required=False),
    "similar": _paths.cohort("similar", "exp", required=False),
    "sabmark": _paths.cohort("sabmark", "exp", "COHORT_EXP_OVERRIDE",
                             required=False),
}
COHORT_REPS = {
    "novel": _paths.cohort("novel", "reps", required=False),
    "similar": _paths.cohort("similar", "reps", required=False),
    "sabmark": _paths.cohort("sabmark", "reps", "COHORT_REPS_OVERRIDE",
                             required=False),
}

# the generalized sweep only runs these; kept configurable for back-compat
RES_RULES = ["contacts", "conserved", "random"]
RES_N = [10, 20, 40]            # absolute counts
RES_PCT = [5, 10, 20]          # percent-of-length counts (overlap N by design)
CONV_RULES = ["contacts", "conserved"]
CONV_SETS = [1, 2, 3, 4]
CONV_N = 40                    # disjoint-set test, absolute
CONV_PCT = 20                  # disjoint-set test, percent


# --------------------------------------------------------------- structure I/O
def find_model(d):
    for cand in (d, d + "_nomsa"):
        h = glob.glob(os.path.join(cand, "*", "*model.cif"))
        if h:
            return h[0]
    return None


def find_experimental(prot, exp_dir):
    for root, _, files in os.walk(exp_dir):
        for f in files:
            if os.path.splitext(f)[0].lower() == prot.lower():
                return os.path.join(root, f)
    return None


def find_npz(d):
    for cand in (d, d + "_nomsa"):
        h = glob.glob(os.path.join(cand, "*", "*_embeddings",
                                   "*_intermediates.npz"))
        if not h:
            h = glob.glob(os.path.join(cand, "*", "*_intermediates.npz"))
        if h:
            return h[0]
    return None


OST_SIF = _paths.get("ost.sif", "OST_SIF", required=False)
OST_BIND = _paths.get("ost.bind", "OST_BIND", required=False)
OST_LOCALBIN = _paths.get("ost.local_bin", "OST_LOCALBIN", required=False)
_HAVE_OST = {}


def _have_ost():
    if "ok" not in _HAVE_OST:
        try:
            subprocess.run(["ost", "--version"], capture_output=True)
            _HAVE_OST["ok"] = True
        except FileNotFoundError:
            _HAVE_OST["ok"] = False
    return _HAVE_OST["ok"]


def ost(model, ref, out_json, force=False):
    if model is None or ref is None:
        return None
    if os.path.exists(out_json) and not force:
        try:
            return json.load(open(out_json))
        except Exception:
            pass
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    base = ["ost", "compare-structures", "-m", model, "-r", ref,
            "--lddt", "--tm-score", "--output", out_json]
    # ost only exists inside the apptainer container; if we are running in the
    # bare conda env, wrap the call. Python stays in the good env, only the OST
    # subprocess is containerized.
    if _have_ost():
        cmd = base
    else:
        cmd = ["apptainer", "exec", "--nv",
               "--bind", OST_BIND, "--bind", OST_LOCALBIN,
               "--env", f"PATH={OST_LOCALBIN}:" + os.environ.get("PATH", ""),
               OST_SIF] + base
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        return json.load(open(out_json))
    except Exception:
        return None


def v(d, k):
    return d[k] if d and k in d and d[k] is not None else np.nan


def nres(cif):
    try:
        import gemmi
        st = gemmi.read_structure(cif)
        return sum(1 for ch in st[0] for r in ch if r.is_amino_acid())
    except Exception:
        return None


# --------------------------------------------------------------- references
def resolve_refs(prot, cohort="novel"):
    reps = COHORT_REPS[cohort]
    # The reps-dir models are the FULLY-RECYCLED predictions (TM ~0.95). The
    # interventions/*_msa and r1_msa runs are recycle-0 passes: valid for reading
    # a representation, but the STRUCTURE never converges (TM ~0.4), so they must
    # never be used as a structural reference. Prefer the reps dir first; fall
    # back to interventions only if the reps model is somehow missing.
    msa_cands = [os.path.join(reps, prot),                 # fully-recycled: use
                 os.path.join(INTERV, f"{prot}_msa"),      # recycle-0: fallback
                 os.path.join(INTERV, f"{prot}_a1_msa"),
                 os.path.join(INTERV, f"{prot}_r1_msa"),
                 os.path.join(INTERV, "r1_msa", prot),
                 os.path.join(INTERV, "r1_msa")]
    msa_ref = next((find_model(c) for c in msa_cands if find_model(c)), None)
    nomsa_cands = [os.path.join(reps, "_nomsa", prot),     # fully-recycled: use
                   os.path.join(INTERV, f"{prot}_a0_nomsa")]  # fallback
    nomsa_ref = next((find_model(c) for c in nomsa_cands if find_model(c)), None)
    return msa_ref, nomsa_ref


# --------------------------------------------------------------- per protein
def score_protein(prot, cohort, force, want_csv):
    exp_dir = COHORT_EXP[cohort]
    exp = find_experimental(prot, exp_dir)
    msa_ref, nomsa_ref = resolve_refs(prot, cohort)
    if exp is None or msa_ref is None or nomsa_ref is None:
        print(f"\nprotein {prot}: missing refs "
              f"(exp={bool(exp)} msa={bool(msa_ref)} nomsa={bool(nomsa_ref)}); "
              f"skipping")
        return []

    n_ref, n_non = nres(msa_ref), nres(nomsa_ref)
    if n_ref and n_non and n_ref != n_non:
        print(f"  !! {prot}: MSA ref {n_ref} res != no-MSA ref {n_non} res; "
              f"wrong reference, fix before trusting")

    j_msa = ost(msa_ref, exp, os.path.join(CACHE, prot, "ref_msa.json"), force)
    j_non = ost(nomsa_ref, exp, os.path.join(CACHE, prot, "ref_nomsa.json"), force)
    tm_msa, tm_non = v(j_msa, "tm_score"), v(j_non, "tm_score")
    span = tm_msa - tm_non

    print(f"\nprotein {prot}  (cohort {cohort})")
    print(f"  no MSA   TM {tm_non:.3f}  lDDT {v(j_non,'lddt'):.3f}")
    print(f"  full MSA TM {tm_msa:.3f}  lDDT {v(j_msa,'lddt'):.3f}")
    if tm_msa <= tm_non:
        print(f"  !! full-MSA TM <= no-MSA TM: reference broken, recovery moot")
    print(f"  recovery = (TM - {tm_non:.3f}) / {span:.3f}")

    rows = []

    def row(tag):
        m = find_model(os.path.join(_adir(cohort), f"{prot}_{tag}"))
        if m is None:
            return None
        j = ost(m, exp, os.path.join(CACHE, prot, f"{tag}.json"), force)
        jm = ost(m, msa_ref, os.path.join(CACHE, prot, f"{tag}_vs_msa.json"),
                 force)
        jn = ost(m, nomsa_ref, os.path.join(CACHE, prot, f"{tag}_vs_nomsa.json"),
                 force)
        tm, ld = v(j, "tm_score"), v(j, "lddt")
        r = dict(protein=prot, cohort=cohort, tag=tag, tm=tm, lddt=ld,
                 rec=(tm - tm_non) / span if span > 1e-6 else np.nan,
                 to_msa=v(jm, "tm_score"), to_nomsa=v(jn, "tm_score"))
        rows.append(r)
        return r

    def block(title, tags):
        print(f"\n  {title}")
        print(f"    {'tag':<24}{'lDDT':>7}{'TM':>7}{'recov':>8}"
              f"{'->MSA':>8}{'->noMSA':>9}")
        print("    " + "-" * 62)
        for t in tags:
            r = row(t)
            if r is None:
                print(f"    {t:<24}{'not run':>7}")
                continue
            print(f"    {r['tag']:<24}{r['lddt']:>7.3f}{r['tm']:>7.3f}"
                  f"{r['rec']:>8.2f}{r['to_msa']:>8.3f}{r['to_nomsa']:>9.3f}")

    print("\n  " + "=" * 66)
    print("  HOW FEW ANCHORS ARE SUFFICIENT?")
    print("  " + "=" * 66)
    for rule in RES_RULES:
        block(f"rule: {rule}  (absolute N)",
              [f"res_{rule}_{n}" for n in RES_N])
        block(f"rule: {rule}  (percent of length)",
              [f"res_{rule}_p{p}" for p in RES_PCT])

    print("\n  " + "=" * 66)
    print("  DISJOINT SETS: different residues, same size, at N=40 and 20%")
    print("  set1-4 share NO residues (fixed pool permutation sliced by setid in")
    print("  af3_anchors.py). If four disjoint sets each recover comparably, no")
    print("  single set is privileged -- sufficiency is distributed. Read this")
    print("  ONLY where recovery is high; convergence at low recovery just means")
    print("  every set is equally weak. Run at N=40/20%, where contacts has")
    print("  separated from random -- not at N=10, where it has not.")
    print("  " + "=" * 66)
    for rule in CONV_RULES:
        block(f"{rule}: disjoint sets @ N={CONV_N} (REAL test)",
              [f"conv_{rule}_n{CONV_N}_set{s}" for s in CONV_SETS])
        block(f"{rule}: disjoint sets @ {CONV_PCT}% (REAL test)",
              [f"conv_{rule}_p{CONV_PCT}_set{s}" for s in CONV_SETS])

    return rows


# --------------------------------------------------------------- reps mode
def load_cn(path_dir):
    """load the CN (final Pairformer) pair representation for a run, mean-pooled
    over the upper triangle to a fixed vector so runs of one protein compare.

    key can be forced via the AF3_CN_KEY env var once we know the real name.
    Set AF3_REPS_DEBUG=1 to print the available keys once."""
    f = find_npz(path_dir)
    if f is None:
        return None
    try:
        z = np.load(f)
    except Exception:
        return None
    if os.environ.get("AF3_REPS_DEBUG") == "1" and not load_cn._printed:
        sys.stderr.write(f"[reps] npz keys in {os.path.basename(f)}:\n")
        for k in z.files:
            sh = z[k].shape if hasattr(z[k], "shape") else "?"
            sys.stderr.write(f"[reps]   {k}  {sh}\n")
        load_cn._printed = True
    forced = os.environ.get("AF3_CN_KEY")
    key = None
    prefs = ([forced] if forced else []) + [
        "checkpoint_cn_pair", "cn_pair", "checkpoint_c_pair",
        "checkpoint_c1_pair", "pair_cn", "pair"]
    for k in prefs:
        if k and k in z.files:
            key = k
            break
    if key is None:
        # last resort: the LATEST pair checkpoint. But avoid checkpoint_b_pair,
        # which is the INJECTION point -- using it would make every anchor run
        # look like no-MSA (the injection's downstream effect is not in B yet in
        # a num_recycles=0 pass). Prefer any pair key that is not B.
        cand = [k for k in z.files if "pair" in k.lower()
                and "_b_" not in k.lower() and not k.lower().endswith("b_pair")]
        if not cand:
            cand = [k for k in z.files if "pair" in k.lower()]
        if not cand:
            return None
        key = sorted(cand)[-1]
    P = z[key].astype(np.float32)
    # IMPORTANT: do NOT mean-pool. Averaging L*L pairs into a single 128-vector
    # washes out exactly the localized change the anchors make, which is why the
    # pooled metric showed anchor runs sitting near no-MSA while their structures
    # recovered to TM 0.77. Flatten the upper triangle instead and keep every
    # pair, so the cosine is over the actual representation.
    if P.ndim == 3:
        L = P.shape[0]
        iu = np.triu_indices(L, 1)
        return P[iu].ravel()
    return P.ravel()


load_cn._printed = False


def reps_convergence(prot, cohort):
    """Do different sufficient anchor sets converge to the same CN rep?

    Cosine distances among the convergence-set runs, against the full-MSA CN as
    the target and the no-MSA CN as the floor. Small spread among the anchor
    runs AND small distance to the MSA target = the trunk reaches one internal
    state regardless of which anchors were used.
    """
    reps_dir = COHORT_REPS[cohort]
    cn_msa = load_cn(os.path.join(reps_dir, prot))
    cn_non = load_cn(os.path.join(reps_dir, "_nomsa", prot))
    tags = ([f"conv_{r}_n{CONV_N}_set{s}" for r in CONV_RULES for s in CONV_SETS] +
            [f"conv_{r}_p{CONV_PCT}_set{s}" for r in CONV_RULES for s in CONV_SETS])
    vecs, names = [], []
    for t in tags:
        cv = load_cn(os.path.join(_adir(cohort), f"{prot}_{t}"))
        if cv is not None:
            vecs.append(cv)
            names.append(t)

    if len(vecs) < 2:
        print(f"\n  {prot}: <2 convergence reps found; run the conv_* sweep")
        return None

    V = np.stack(vecs)

    def cos(a, b):
        return 1 - float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

    # pairwise spread among the anchor runs
    D = np.zeros((len(V), len(V)))
    for i in range(len(V)):
        for j in range(len(V)):
            D[i, j] = cos(V[i], V[j])
    iu = np.triu_indices(len(V), 1)
    spread = float(D[iu].mean())

    to_msa = to_non = np.nan
    if cn_msa is not None:
        to_msa = float(np.mean([cos(v, cn_msa) for v in V]))
    if cn_non is not None:
        to_non = float(np.mean([cos(v, cn_non) for v in V]))

    # the endpoint separation is the natural yardstick: how far apart are the
    # two reference representations from each other?
    endpoint_gap = np.nan
    if cn_msa is not None and cn_non is not None:
        endpoint_gap = cos(cn_msa, cn_non)

    print(f"\n  {prot} representation convergence (CN pair, cosine, unpooled):")
    print(f"    runs compared                                   : {len(V)}")
    print(f"    mean pairwise spread AMONG the anchor runs      : {spread:.4f}")
    print(f"    mean distance to full-MSA CN (target)           : {to_msa:.4f}")
    print(f"    mean distance to no-MSA CN (floor)              : {to_non:.4f}")
    print(f"    distance BETWEEN the two endpoints              : {endpoint_gap:.4f}")
    if np.isfinite(to_msa) and np.isfinite(to_non):
        # Report position as a fraction of the endpoint gap, CLAMPED and honest.
        # frac = 0 means sitting on the no-MSA rep, 1 means on the full-MSA rep.
        # Values outside [0,1] mean the anchor runs are NOT on the line between
        # the endpoints -- they are somewhere else in representation space, which
        # is itself the interesting case and must not be hidden by a formula.
        denom = to_msa + to_non
        frac = to_non / denom if denom > 1e-9 else np.nan
        print(f"    -> anchor runs sit {frac*100:4.0f}% of the way from no-MSA "
              f"toward full-MSA")
        if np.isfinite(endpoint_gap) and (to_msa + to_non) > 1.5 * endpoint_gap:
            print(f"    !! both distances exceed the endpoint gap: the anchor")
            print(f"       runs are OFF the no-MSA -> full-MSA line, i.e. a third")
            print(f"       region of representation space, not an interpolation.")
        if spread < 0.05 * max(to_msa, to_non):
            print(f"    ** spread is tiny relative to the distances: the anchor")
            print(f"       runs land on essentially ONE representation regardless")
            print(f"       of which residues were used -- convergence.")
    return dict(protein=prot, cohort=cohort, n=len(V), spread=spread,
                to_msa=to_msa, to_nomsa=to_non, endpoint_gap=endpoint_gap)


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("proteins", nargs="*", default=[])
    ap.add_argument("--list", default=None, help="file of protein IDs")
    ap.add_argument("--cohort", default="novel", choices=["novel", "similar", "sabmark"])
    ap.add_argument("--reps", action="store_true",
                    help="also measure representation convergence")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="skip proteins already present in --csv and append to it")
    args = ap.parse_args()

    prots = list(args.proteins)
    if args.list:
        with open(args.list) as fh:
            prots += [x.strip() for x in fh if x.strip()]
    if not prots:
        prots = ["7DBU"]

    # ---- incremental CSV -----------------------------------------------------
    # Rows are written and flushed AFTER EACH PROTEIN, not accumulated to the end.
    # Scoring 190 proteins is thousands of OST calls and takes hours; buffering
    # everything meant a single Ctrl-C threw away the whole run. Now an interrupt
    # costs at most the protein in progress.
    #
    # --resume skips proteins already present in the CSV, so a killed run can be
    # restarted and will pick up where it stopped instead of re-scoring.
    done_prots = set()
    csv_exists = bool(args.csv) and os.path.exists(args.csv) and os.path.getsize(args.csv) > 0
    if args.csv and args.resume and csv_exists:
        try:
            with open(args.csv) as fh:
                for r in csv.DictReader(fh):
                    if r.get("protein"):
                        done_prots.add(r["protein"])
            print(f"resume: {len(done_prots)} proteins already in {args.csv}, skipping them")
        except Exception as e:
            print(f"resume: could not read {args.csv} ({e}); starting fresh")
            done_prots = set()

    FIELDS = ["protein", "cohort", "tag", "tm", "lddt", "rec", "to_msa", "to_nomsa"]
    csv_fh = csv_w = None
    if args.csv:
        append = args.resume and csv_exists and done_prots
        csv_fh = open(args.csv, "a" if append else "w", newline="")
        csv_w = csv.DictWriter(csv_fh, fieldnames=FIELDS, extrasaction="ignore")
        if not append:
            csv_w.writeheader()
            csv_fh.flush()

    all_rows = []
    conv_rows = []
    n_written = 0
    try:
        for prot in prots:
            if prot in done_prots:
                print(f"\nprotein {prot}: already scored (resume), skipping")
                continue
            rows = score_protein(prot, args.cohort, args.force, args.csv)
            all_rows += rows
            if csv_w and rows:
                csv_w.writerows(rows)
                csv_fh.flush()          # survive an interrupt / crash
                os.fsync(csv_fh.fileno())
                n_written += len(rows)
            if args.reps:
                c = reps_convergence(prot, args.cohort)
                if c:
                    conv_rows.append(c)
    except KeyboardInterrupt:
        print(f"\n!! interrupted -- {n_written} rows already written to {args.csv}")
        print("   re-run with --resume to continue from here")
    finally:
        if csv_fh:
            csv_fh.close()

    # cohort-level convergence summary: the Shakhnovich-vs-Skolnick discriminator
    if args.reps and conv_rows:
        print("\n" + "=" * 70)
        print("COHORT CONVERGENCE SUMMARY")
        print("=" * 70)
        sp = np.nanmean([c["spread"] for c in conv_rows])
        tm = np.nanmean([c["to_msa"] for c in conv_rows])
        print(f"  cohort {args.cohort}: {len(conv_rows)} proteins")
        print(f"  mean spread among anchor runs : {sp:.4f}")
        print(f"  mean distance to MSA target   : {tm:.4f}")
        print(f"  Compare this between novel and similar: if similar converges")
        print(f"  tighter (lower spread, closer to target), that favors the")
        print(f"  memorization reading; equal convergence favors a basin.")

    if args.csv:
        print(f"\nwrote {args.csv} ({n_written} runs this session)")


if __name__ == "__main__":
    main()