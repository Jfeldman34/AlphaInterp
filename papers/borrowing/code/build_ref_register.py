#!/usr/bin/env python3
"""
build_ref_register.py -- turn the prior paper's SABmark structural alignments into the
register TSV that foldseek_register.py compare and register_jitter.py both consume.

Input A: sabmark_reduced_similarity_alignments.csv, with columns
         domain_i, domain_j, group_id, set_name, percent_identity, n_aligned,
         alignment_json -- the last a JSON list of [i, j] residue-index pairs.
         Identifiers there use a colon ('group105:d1bk1__').

Input B: sabmark_pairs_unique.tsv, the 47 selected pairs, identifiers with an
         underscore ('group105_d1bk1__').

Output:  target, donor, i, j -- 0-based, one row per correspondence, BOTH directions
         per pair (each protein once as target, once as donor), which is the 94
         ordered transplants the paper reports.

Indexing base is detected, not assumed: every index is checked against the query
length in the AF3 input json. If any index equals a chain length, the file is 1-based
and everything is shifted by one; the chosen base is reported. Pass --base to force it.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

csv.field_size_limit(10 ** 8)   # alignment_json is a long single field


def norm(name):
    """'group105:d1bk1__' and 'group105_d1bk1__' -> one canonical key."""
    return name.strip().replace(":", "_")


def read_selected(path):
    pairs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 2 or parts[0].lower() in ("target", "query", "domain_i"):
                continue
            pairs.append((norm(parts[0]), norm(parts[1])))
    return pairs


def read_alignments(path):
    """{(a,b): [(i,j)...]} keyed in the CSV's own orientation."""
    out = {}
    meta = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            a = norm(row["domain_i"])
            b = norm(row["domain_j"])
            aln = [(int(x), int(y)) for x, y in json.loads(row["alignment_json"])]
            out[(a, b)] = aln
            meta[(a, b)] = dict(
                group=row.get("group_id"), set_name=row.get("set_name"),
                identity=row.get("percent_identity"), n_aligned=row.get("n_aligned"))
    return out, meta


def query_len(json_glob, name):
    p = json_glob.format(id=name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return len(json.load(fh)["sequences"][0]["protein"]["sequence"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alignments", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--json-glob", required=True,
                    help="AF3 input template, '{id}/{id}_data.json'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", type=int, choices=[0, 1], default=None,
                    help="force the input indexing base instead of detecting it")
    ap.add_argument("--one-direction", action="store_true",
                    help="emit only the orientation given in the pairs file")
    args = ap.parse_args()

    selected = read_selected(args.pairs)
    aln, meta = read_alignments(args.alignments)
    print(f"{len(selected)} selected pairs, {len(aln)} alignments in the CSV",
          file=sys.stderr)

    lens = {}
    for a, b in selected:
        for n in (a, b):
            if n not in lens:
                lens[n] = query_len(args.json_glob, n)
    missing = [n for n, L in lens.items() if L is None]
    if missing:
        print(f"WARNING: no input json for {len(missing)} domains, e.g. "
              f"{missing[:3]} -- their indices cannot be range-checked",
              file=sys.stderr)

    # --- resolve each selected pair against the CSV, either orientation ------
    resolved = []
    for a, b in selected:
        if (a, b) in aln:
            resolved.append((a, b, aln[(a, b)], False))
        elif (b, a) in aln:
            # CSV holds it as (b,a): swap each pair so i indexes a
            resolved.append((a, b, [(j, i) for i, j in aln[(b, a)]], True))
        else:
            print(f"ERROR: no alignment for {a} / {b}", file=sys.stderr)
    if len(resolved) != len(selected):
        print(f"resolved {len(resolved)} of {len(selected)} pairs", file=sys.stderr)

    # --- detect the indexing base -------------------------------------------
    if args.base is not None:
        base = args.base
        why = "forced"
    else:
        max_i = defaultdict(int)
        min_idx = None
        for a, b, pairs, _ in resolved:
            for i, j in pairs:
                max_i[a] = max(max_i[a], i)
                max_i[b] = max(max_i[b], j)
                m = min(i, j)
                min_idx = m if min_idx is None else min(min_idx, m)
        overflow = [n for n, mx in max_i.items()
                    if lens.get(n) is not None and mx >= lens[n]]
        if overflow:
            base = 1
            why = (f"{len(overflow)} domains have an index at or past their chain "
                   f"length under 0-based (e.g. {overflow[:3]})")
        elif min_idx is not None and min_idx == 0:
            base = 0
            why = "an index of 0 appears, so it cannot be 1-based"
        else:
            base = 0
            why = ("every index fits the chain under 0-based and none is 0; "
                   "assuming 0-based -- verify, or pass --base")
        print(f"indexing base: {base} ({why})", file=sys.stderr)

    shift = -1 if base == 1 else 0

    # --- emit ---------------------------------------------------------------
    rows = []
    stats = []
    for a, b, pairs, swapped in resolved:
        La, Lb = lens.get(a), lens.get(b)
        fwd, dropped = [], 0
        for i, j in pairs:
            i2, j2 = i + shift, j + shift
            if i2 < 0 or j2 < 0:
                dropped += 1
                continue
            if (La is not None and i2 >= La) or (Lb is not None and j2 >= Lb):
                dropped += 1
                continue
            fwd.append((i2, j2))

        directions = [(a, b, fwd)]
        if not args.one_direction:
            directions.append((b, a, [(j, i) for i, j in fwd]))

        for t, d, ps in directions:
            for i, j in sorted(ps):
                rows.append((t, d, i, j))
            m = meta.get((a, b)) or meta.get((b, a)) or {}
            stats.append(dict(
                target=t, donor=d, n_pairs=len(ps),
                target_len=lens.get(t), donor_len=lens.get(d),
                coverage=(len(ps) / lens[t]) if lens.get(t) else None,
                dropped_out_of_range=dropped,
                csv_orientation_swapped=int(swapped),
                group=m.get("group"), set_name=m.get("set_name"),
                percent_identity=m.get("identity"), csv_n_aligned=m.get("n_aligned"),
            ))

    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["target", "donor", "i", "j"])
        w.writerows(rows)

    sp = os.path.splitext(args.out)[0] + "_stats.csv"
    with open(sp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)

    cov = sorted(s["coverage"] for s in stats if s["coverage"])
    npr = sorted(s["n_pairs"] for s in stats)
    tot_dropped = sum(s["dropped_out_of_range"] for s in stats)
    print(f"\nwrote {len(rows)} correspondences over {len(stats)} ordered targets",
          file=sys.stderr)
    if npr:
        print(f"  median aligned pairs  {npr[len(npr)//2]}", file=sys.stderr)
    if cov:
        print(f"  median coverage       {cov[len(cov)//2]:.3f}", file=sys.stderr)
    if tot_dropped:
        print(f"  WARNING: dropped {tot_dropped} out-of-range correspondences; "
              f"if this is large the base is wrong", file=sys.stderr)
    print(f"  {args.out}\n  {sp}", file=sys.stderr)


if __name__ == "__main__":
    main()