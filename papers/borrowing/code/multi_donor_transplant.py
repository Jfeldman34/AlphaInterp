#!/usr/bin/env python3
"""
multi_donor_transplant.py -- transplant TWO donors' alignments onto one target.

Extends SI Algorithm 1 (gapped transplant) from one donor to two. Each donor's
rows are written onto the target's columns through that donor's register and
gapped everywhere else; the two row sets are then concatenated. The target's own
sequence is row 1. No templates, no paired MSA.

Two modes, differing ONLY in columns both registers claim:

  stack      both donors write the contested column. Each donor's view of its
             own region stays intact, but AF3 sees two unrelated proteins'
             evidence for the same position.

  partition  the better donor (the one listed first) owns every contested
             column; the second donor contributes only where the first is
             silent. "Primary transplant plus filler."

Donor rows come from each donor's AF3 data-pipeline output (unpairedMsa, a3m).
Lowercase insertion columns are dropped so each row indexes by donor residue.

usage:
  multi_donor_transplant.py \
      --register1 donors_A.tsv.register.tsv \
      --register2 donors_B.tsv.register.tsv \
      --target-glob 'features_viral_msa/{id}/{id}_data.json' \
      --donor-glob  'msa_all37/{id}/{id}_data.json' \
      --mode stack --out features_transplant_2donor --tag stack2

Writes <out>/<target>__<donor1>+<donor2>__<tag>/..._data.json plus a stats CSV.
"""
import argparse, collections, csv, glob, json, os, sys


# ----------------------------------------------------------------- loading
def load_register(path):
    """TSV with columns target, donor, i, j (0-based). Returns
    {target: (donor, [(i, j), ...])}, keeping one donor per target."""
    reg, donor_of = collections.defaultdict(list), {}
    with open(path) as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        need = {"target", "donor", "i", "j"}
        if not need <= set(rdr.fieldnames or []):
            sys.exit(f"{path}: expected columns {sorted(need)}, got {rdr.fieldnames}")
        for r in rdr:
            t = r["target"].strip()
            d = r["donor"].strip()
            if t in donor_of and donor_of[t] != d:
                continue                      # first donor seen wins
            donor_of[t] = d
            reg[t].append((int(r["i"]), int(r["j"])))
    return {t: (donor_of[t], sorted(set(v))) for t, v in reg.items()}


def protein_of(path):
    for s in json.load(open(path)).get("sequences", []):
        if s.get("protein"):
            return s["protein"]
    return None


def find_json(template, name):
    for n in (name, name.lower(), name.upper()):
        hits = glob.glob(template.format(id=n))
        if hits:
            return hits[0]
    return None


def a3m_rows(msa):
    """a3m -> list of query-length strings (insertion columns dropped)."""
    if not msa:
        return []
    names, seqs, cur = [], [], []
    for line in msa.splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur)); cur = []
            names.append(line[1:].split()[0] if len(line) > 1 else "")
        elif line:
            cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    out = []
    for s in seqs:
        out.append("".join(c for c in s if not c.islower() and c != "."))
    return out


# ----------------------------------------------------------------- building
def transplant_rows(L, reg, donor_rows):
    """One donor's rows mapped onto a length-L target, gapped elsewhere."""
    out = []
    for row in donor_rows:
        buf = ["-"] * L
        ok = False
        for i, j in reg:
            if 0 <= i < L and 0 <= j < len(row):
                c = row[j]
                if c not in ("-", "."):
                    buf[i] = c
                    ok = True
        if ok:
            out.append("".join(buf))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register1", required=True, help="primary donor register TSV")
    ap.add_argument("--register2", required=True, help="secondary donor register TSV")
    ap.add_argument("--target-glob", required=True,
                    help="target AF3 json template with {id}")
    ap.add_argument("--donor-glob", required=True,
                    help="donor AF3 json template with {id} (must carry unpairedMsa)")
    ap.add_argument("--mode", choices=["stack", "partition"], default="stack")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--single", action="store_true",
                    help="also emit the donor-1-only transplant, as a matched control")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="cap total rows per transplant (0 = no cap)")
    args = ap.parse_args()
    tag = args.tag or args.mode

    R1, R2 = load_register(args.register1), load_register(args.register2)
    os.makedirs(args.out, exist_ok=True)
    stats, skipped = [], collections.Counter()

    for t in sorted(R1):
        d1, reg1 = R1[t]
        tj = find_json(args.target_glob, t)
        if not tj:
            skipped["no target json"] += 1; continue
        tp = protein_of(tj)
        if tp is None:
            skipped["no target protein"] += 1; continue
        L = len(tp["sequence"])

        j1 = find_json(args.donor_glob, d1)
        if not j1:
            skipped["no donor1 json"] += 1; continue
        rows1 = a3m_rows((protein_of(j1) or {}).get("unpairedMsa"))[1:]

        have2 = t in R2 and R2[t][0] != d1
        if have2:
            d2, reg2 = R2[t]
            j2 = find_json(args.donor_glob, d2)
            if not j2:
                have2 = False
        if have2:
            rows2 = a3m_rows((protein_of(j2) or {}).get("unpairedMsa"))[1:]
            if not rows2:
                have2 = False
        if not have2:
            d2, reg2, rows2 = "", [], []
            skipped["no second donor"] += 1

        cov1 = {i for i, _ in reg1}
        reg2_eff = ([p for p in reg2 if p[0] not in cov1]
                    if args.mode == "partition" else list(reg2))
        cov2 = {i for i, _ in reg2_eff}

        body = transplant_rows(L, reg1, rows1)
        if reg2_eff:
            body += transplant_rows(L, reg2_eff, rows2)
        if args.max_rows and len(body) > args.max_rows:
            body = body[:args.max_rows]
        if not body:
            skipped["empty transplant"] += 1; continue

        name = f"{t}__{d1}" + (f"+{d2}" if d2 else "") + f"__{tag}"
        safe = name.replace("/", "_")
        msa = f">query\n{tp['sequence']}\n" + "".join(
            f">donor_{k}\n{r}\n" for k, r in enumerate(body))
        rec = {"name": safe, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
               "sequences": [{"protein": {"id": "A", "sequence": tp["sequence"],
                                          "unpairedMsa": msa, "pairedMsa": "",
                                          "templates": []}}]}
        d = os.path.join(args.out, safe); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{safe}_data.json"), "w") as fh:
            json.dump(rec, fh)

        stats.append(dict(target=t, donor1=d1, donor2=d2, length=L,
                          pairs1=len(reg1), pairs2=len(reg2_eff),
                          pairs2_raw=len(reg2),
                          rows1=len(rows1), rows2=len(rows2), rows_total=len(body),
                          cov1=round(len(cov1) / L, 4),
                          cov_union=round(len(cov1 | cov2) / L, 4),
                          cov_gain=round(len(cov2 - cov1) / L, 4),
                          overlap=len({i for i, _ in reg2} & cov1)))

    if not stats:
        sys.exit("nothing written")
    sp = os.path.join(args.out, f"multi_donor_stats_{tag}.csv")
    with open(sp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats[0])); w.writeheader(); w.writerows(stats)

    import statistics as st
    two = [s for s in stats if s["donor2"]]
    print(f"mode {args.mode}: {len(stats)} transplants, {len(two)} with a second donor")
    print(f"  median coverage  donor1 {st.median([s['cov1'] for s in stats]):.3f}"
          f"  ->  union {st.median([s['cov_union'] for s in stats]):.3f}")
    if two:
        print(f"  median coverage gained from donor2: "
              f"{st.median([s['cov_gain'] for s in two]):+.3f}")
        print(f"  median rows {st.median([s['rows_total'] for s in two]):.0f} "
              f"(donor1 alone {st.median([s['rows1'] for s in two]):.0f})")
        print(f"  median contested columns: {st.median([s['overlap'] for s in two]):.0f}")
    for k, v in skipped.items():
        print(f"  skipped/degraded: {k} x{v}")
    print(f"  stats -> {sp}")


if __name__ == "__main__":
    main()
