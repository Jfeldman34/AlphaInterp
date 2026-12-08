#!/usr/bin/env python3
"""Audit the released accession tables against the manuscript.

Reads ONLY papers/borrowing/data/*.csv -- nothing from the working tree -- so a pass
means the release reproduces the paper on its own.

    cd /storage/project/r-jskolnick3-0/jfeldman34/alphainterp
    python3 -I papers/borrowing/code/verify_release.py

Or point it anywhere:  python3 -I verify_release.py <data_dir>
"""
import csv, os, statistics as st, sys, collections
import numpy as np
from scipy.stats import wilcoxon

D = sys.argv[1] if len(sys.argv) > 1 else "papers/borrowing/data"
med = st.median
FAIL = []

def rd(n):
    p = os.path.join(D, n)
    if not os.path.exists(p):
        FAIL.append(f"missing file {p}"); return []
    return list(csv.DictReader(open(p)))

def f(r, k):
    v = r.get(k, "")
    try: return float(v)
    except (TypeError, ValueError): return None

def col(rows, k):
    return [x for x in (f(r, k) for r in rows) if x is not None]

def m(xs):
    return med(xs) if xs else None

def chk(label, got, want, tol=0.0015):
    ok = (got is not None) and (abs(got - want) <= tol if isinstance(want, float)
                                else got == want)
    print(f"  {'PASS' if ok else 'FAIL'}  {label:54} got {got!s:>10}   paper {want}")
    if not ok: FAIL.append(label)

def recovery(rows, cond):
    out = []
    for r in rows:
        n, o, c = f(r, "tm_no_msa"), f(r, "tm_own_msa"), f(r, cond)
        if None in (n, o, c) or o - n <= 0.05: continue
        out.append((c - n) / (o - n))
    return out

def wil(d):
    d = [x for x in d if x != 0]
    return wilcoxon(d)[1] if len(d) > 5 else float("nan")

# ============================== COHORT ==================================
print("\n=== targets_cohort.csv ===")
T = rd("targets_cohort.csv")
chk("rows", len(T), 346)
chk("distinct target_id", len(set(r["target_id"] for r in T)), 346)
chk("all have a donor", sum(int(r["has_donor"]) for r in T), 346)
chk("median no MSA", m(col(T, "tm_no_msa")), 0.372)
chk("median transplant d1", m(col(T, "tm_transplant_d1")), 0.707)
chk("median template d1", m(col(T, "tm_template_d1")), 0.708)
chk("median own MSA", m(col(T, "tm_own_msa")), 0.871)

rec = recovery(T, "tm_transplant_d1")
chk("recovery-defined targets", len(rec), 291)
chk("median recovery", m(rec), 0.744)
rect = recovery(T, "tm_template_d1")
chk("median template recovery", m(rect), 0.683)

d = [f(r, "tm_transplant_d1") - f(r, "tm_no_msa") for r in T]
chk("transplant better than no MSA", sum(1 for x in d if x > 0), 282)
d = [f(r, "tm_transplant_d1") - f(r, "tm_own_msa") for r in T]
chk("transplant better than own", sum(1 for x in d if x > 0), 45)
d = [f(r, "tm_own_msa") - f(r, "tm_no_msa") for r in T]
chk("own worse than no MSA", sum(1 for x in d if x < 0), 25)

H = [r for r in T if f(r, "tm_no_msa") < 0.5]
chk("hard targets (no-MSA < 0.5)", len(H), 253)
chk("  hard, median no MSA", m(col(H, "tm_no_msa")), 0.313)
chk("  hard, median transplant", m(col(H, "tm_transplant_d1")), 0.665)
rh = recovery(H, "tm_transplant_d1")
chk("  hard, recovery-defined", len(rh), 246)
chk("  hard, median recovery", m(rh), 0.786)
chk("  hard, improved", sum(1 for r in H
                            if f(r, "tm_transplant_d1") > f(r, "tm_no_msa")), 226)

dep = [r for r in T if (f(r, "own_msa_rows") or 0) > 0]
chk("targets holding an alignment at all", len(dep), 341)
sh = [r for r in T if (f(r, "own_msa_rows") or 0) <= 10]
print(f"  note  targets at <= 10 sequences (zero included): {len(sh)};"
      f" the paper's 31 is over all 351, not the released 346")

print("\n=== donors_cohort.csv ===")
Dn = rd("donors_cohort.csv")
by = collections.defaultdict(list)
for r in Dn: by[r["role"]].append(r)
chk("roles present", sorted(by), ["swissprot_d1", "swissprot_d2"])
chk("swissprot_d1 rows", len(by["swissprot_d1"]), 346)
print(f"  note  swissprot_d2 rows: {len(by['swissprot_d2'])}")
d1 = by["swissprot_d1"]
chk("d1 median register coverage", m(col(d1, "register_coverage")), 0.799, tol=0.002)
chk("d1 median donor MSA rows", m(col(d1, "donor_msa_rows")), 9902.0, tol=1)
chk("d1 median target-donor TM", m(col(d1, "target_donor_tm")), 0.607)
chk("d1 donors at TM >= 0.5", sum(1 for x in col(d1, "target_donor_tm") if x >= 0.5), 210)
bad = [r["target_id"] for r in Dn if (f(r, "fident") or 0) > 0.2001]
chk("donors above the 0.20 identity cut", len(bad), 0)
chk("every donor has an accession",
    sum(1 for r in Dn if not r["uniprot_accession"]), 0)
chk("d1 criterion is fident",
    len({r["selection_criterion"] for r in d1}), 1)
tids = {r["target_id"] for r in T}
chk("donor rows whose target is not released",
    len({r["target_id"] for r in Dn} - tids), 0)

# ============================== VIRAL ===================================
print("\n=== targets_viral.csv ===")
V = rd("targets_viral.csv")
chk("rows", len(V), 37)
chk("median no MSA", m(col(V, "tm_no_msa")), 0.377)
chk("median template", m(col(V, "tm_template_d1")), 0.452)
chk("median transplant d1", m(col(V, "tm_transplant_d1")), 0.493)
chk("median own MSA", m(col(V, "tm_own_msa")), 0.758)
d = [f(r, "tm_transplant_d1") - f(r, "tm_no_msa") for r in V]
chk("transplant better than no MSA", sum(1 for x in d if x > 0), 25)
d = [f(r, "tm_template_d1") - f(r, "tm_no_msa") for r in V]
chk("template better than no MSA", sum(1 for x in d if x > 0), 28)
rv = recovery(V, "tm_transplant_d1")
chk("recovery-defined", len(rv), 32)
chk("median recovery", m(rv), 0.268)

B = [r for r in V if f(r, "tm_bfvd_d1") is not None]
chk("targets with a BFVD score", len(B), 31)
chk("BFVD median", m(col(B, "tm_bfvd_d1")), 0.532)
chk("  Swiss-Prot median on those 31", m([f(r, 'tm_transplant_d1') for r in B]), 0.493)
d = [f(r, "tm_bfvd_d1") - f(r, "tm_transplant_d1") for r in B]
chk("BFVD better than Swiss-Prot", sum(1 for x in d if x > 0), 24)
chk("  median difference", m(d), 0.036, tol=0.002)
chk("  Wilcoxon p", round(wil(d), 4), 0.0149, tol=0.002)

print("\n=== donors_viral.csv ===")
DV = rd("donors_viral.csv")
by = collections.defaultdict(list)
for r in DV: by[r["role"]].append(r)
chk("roles present", sorted(by), ["bfvd_d1", "swissprot_d1", "swissprot_d2"])
chk("swissprot_d1 rows", len(by["swissprot_d1"]), 37)
print(f"  note  swissprot_d2 rows: {len(by['swissprot_d2'])}")
chk("bfvd_d1 rows", len(by["bfvd_d1"]), 31)
v1 = by["swissprot_d1"]
chk("d1 median target-donor TM", m(col(v1, "target_donor_tm")), 0.466)
chk("d1 donors at TM >= 0.7", sum(1 for x in col(v1, "target_donor_tm") if x >= 0.7), 6)
chk("bfvd donors are BFVD database",
    len({r["donor_database"] for r in by["bfvd_d1"]}), 1)
bfvd_t = {r["target_id"].split("_")[0] for r in by["bfvd_d1"]}
scored = {r["target_id"].split("_")[0] for r in B}
print(f"  note  BFVD donors selected for {len(bfvd_t)}, scored for {len(scored)};"
      f" unscored: {sorted(bfvd_t - scored)}")

# ============================= DESIGNED =================================
print("\n=== targets_designed.csv ===")
G = rd("targets_designed.csv")
chk("rows", len(G), 94)
chk("with a donor", sum(int(r["has_donor"]) for r in G), 83)
chk("median no MSA, all 94", m(col(G, "tm_no_msa")), 0.858)
W = [r for r in G if int(r["has_donor"])]
chk("median no MSA, the 83", m(col(W, "tm_no_msa")), 0.863)
chk("median transplant, the 83", m(col(W, "tm_transplant_d1")), 0.873)
chk("median own MSA, the 83", m(col(W, "tm_own_msa")), 0.862)
d = [f(r, "tm_transplant_d1") - f(r, "tm_own_msa") for r in W]
chk("transplant better than own", sum(1 for x in d if x > 0), 49)
d = [f(r, "tm_own_msa") - f(r, "tm_no_msa") for r in W]
chk("own worse than no MSA", sum(1 for x in d if x < 0), 47)

print("\n=== donors_designed.csv ===")
DG = rd("donors_designed.csv")
chk("rows", len(DG), 83)
chk("criterion is global", len({r["selection_criterion"] for r in DG}), 1)
print(f"  criterion value: {sorted({r['selection_criterion'] for r in DG})}")
tdm = col(DG, "target_donor_tm")
chk("median target-donor TM", med(tdm) if tdm else None, 0.605)
gids = {r["target_id"] for r in G}
chk("donor rows whose target is not released",
    len({r["target_id"] for r in DG} - gids), 0)

print("\n=== matched_natural_pairs.csv ===")
M = rd("matched_natural_pairs.csv")
chk("pairs", len(M), 62)
chk("distinct natural partners", len({r["natural_id"] for r in M}), 61)
tm = [f(r, "tm_designed_vs_natural") for r in M]
chk("median fold similarity", m([x for x in tm if x is not None]), 0.845)

print("\n" + "=" * 72)
print("ALL CHECKS PASSED" if not FAIL else f"{len(FAIL)} FAILED:")
for x in FAIL: print("  -", x)
sys.exit(1 if FAIL else 0)