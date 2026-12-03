#!/usr/bin/env python3
"""
score_cohort.py -- TM-score AF3 predictions of the novel cohort against experiment.

Unlike score_transplant.py this does not parse "<target>__from_<donor>__<cond>"
directory names; it takes one condition per invocation and maps a prediction
directory straight onto an experimental mmCIF. That suits the cohort, where the
target set is fixed and the conditions are separate output trees.

  --structures   AF3 output tree, one <name>/ per protein holding *_model.cif
  --experimental directory of <id>.cif experimental structures
  --out          CSV: id, tm_exp, tm_own (optional), lengths, chain used

TM convention follows score_transplant.py: normalised by the PREDICTED structure,
so a domain is scored within its experimental chain rather than penalised for the
chain's extra residues. The experimental chain is chosen by best TM over all
protein chains, which matters because a cohort id like "8ABC_A" names the deposited
chain but AF3 writes its own single chain.

With --reference a second tree is scored too (e.g. the target's own full-MSA
prediction), giving the "vs own fold" column the transplant analyses use.
"""

import argparse
import csv
import glob
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def load_chains(path):
    """Return [(chain_id, coords Nx3, sequence)] for every protein chain."""
    import gemmi
    st = gemmi.read_structure(path)
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    out = []
    for ch in st[0]:
        xyz, seq = [], []
        for res in ch:
            info = gemmi.find_tabulated_residue(res.name)
            if info is None or not info.is_amino_acid():
                continue
            a = res.find_atom("CA", "*")
            if a is None:
                continue
            xyz.append([a.pos.x, a.pos.y, a.pos.z])
            seq.append(info.one_letter_code.upper())
        if len(xyz) >= 10:
            out.append((ch.name, np.array(xyz, dtype=float), "".join(seq)))
    return out


def best_tm(pred_xyz, pred_seq, chains):
    """
    TM of the prediction against the best-matching chain, normalised by the
    prediction's own length.
    """
    from tmtools import tm_align
    best = (0.0, None)
    for cid, xyz, seq in chains:
        try:
            r = tm_align(pred_xyz, xyz, pred_seq, seq)
        except Exception:
            continue
        # tm_norm_chain1 normalises by the first argument == the prediction
        tm = r.tm_norm_chain1
        if tm > best[0]:
            best = (tm, cid)
    return best


def find_model(d):
    for pat in ("*_model.cif", "model.cif", "*/model.cif", "*_model.pdb"):
        hits = sorted(glob.glob(os.path.join(d, pat)))
        if hits:
            return hits[0]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structures", required=True)
    ap.add_argument("--experimental", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default=None,
                    help="second prediction tree to score against (vs own fold)")
    ap.add_argument("--id-map", default=None,
                    help="TSV name/original_id, when directories were sanitised")
    ap.add_argument("--target-from-name", action="store_true",
                    help="directories are named '<target>__<donor>__<cond>'; take "
                         "the text before the first '__' as the experimental id. "
                         "Target ids themselves use a SINGLE underscore "
                         "(<entry>_<chain>), so the double separator is "
                         "unambiguous.")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    name_to_id = {}
    if args.id_map and os.path.exists(args.id_map):
        for r in csv.DictReader(open(args.id_map), delimiter="\t"):
            name_to_id[r["name"]] = r["original_id"]

    dirs = sorted(d for d in glob.glob(os.path.join(args.structures, "*"))
                  if os.path.isdir(d))
    print(f"{len(dirs)} prediction directories", file=sys.stderr)

    rows, missing_model, missing_exp = [], [], []
    for i, d in enumerate(dirs, 1):
        name = os.path.basename(d)
        if args.target_from_name and "__" in name:
            ident = name.split("__", 1)[0]
            donor = name.split("__")[1] if len(name.split("__")) > 1 else ""
        else:
            ident = name_to_id.get(name, name)
            donor = ""

        model = find_model(d)
        if not model:
            missing_model.append(name)
            continue

        exp = None
        for cand in (ident, ident.upper(), ident.lower()):
            p = os.path.join(args.experimental, f"{cand}.cif")
            if os.path.exists(p):
                exp = p
                break
        if not exp:
            missing_exp.append(ident)
            continue

        try:
            pred = load_chains(model)
            if not pred:
                missing_model.append(name)
                continue
            _, pxyz, pseq = pred[0]
            tm_exp, chain = best_tm(pxyz, pseq, load_chains(exp))
        except Exception as e:
            print(f"  {name}: {e}", file=sys.stderr)
            continue

        row = dict(id=ident, name=name, donor=donor, tm_exp=round(tm_exp, 4),
                   exp_chain=chain, pred_len=len(pseq))

        if args.reference:
            rd = None
            for cand in (name, ident, name.lower()):
                p = os.path.join(args.reference, cand)
                if os.path.isdir(p):
                    rd = p
                    break
            row["tm_own"] = ""
            if rd:
                rm = find_model(rd)
                if rm:
                    try:
                        tm_own, _ = best_tm(pxyz, pseq, load_chains(rm))
                        row["tm_own"] = round(tm_own, 4)
                    except Exception:
                        pass
        rows.append(row)

        if i % 50 == 0 or i == len(dirs):
            print(f"  {i}/{len(dirs)} scored", file=sys.stderr)

    cols = ["id", "name", "donor", "tm_exp", "exp_chain", "pred_len"]
    if args.reference:
        cols.append("tm_own")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    v = sorted(r["tm_exp"] for r in rows)
    print(f"\nscored {len(rows)}", file=sys.stderr)
    if v:
        print(f"  median TM vs experiment {v[len(v)//2]:.3f}  "
              f"range {v[0]:.3f}-{v[-1]:.3f}", file=sys.stderr)
        for thr in (0.3, 0.5, 0.7):
            print(f"  TM >= {thr}: {sum(1 for x in v if x >= thr)}/{len(v)}",
                  file=sys.stderr)
    if missing_model:
        print(f"  no model.cif: {len(missing_model)} {missing_model[:3]}",
              file=sys.stderr)
    if missing_exp:
        print(f"  no experimental cif: {len(missing_exp)} {missing_exp[:3]}",
              file=sys.stderr)
    print(f"  {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()