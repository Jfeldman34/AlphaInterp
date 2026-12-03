#!/usr/bin/env python3
"""Transplant one SABmark partner's MSA onto the other's columns via their structural alignment.

For each ordered pair (A <- B), eight AF3 inputs are written:

  alignedown              A's own MSA, every column outside the aligned set gapped
                          (coverage-matched control)
  gapped_matched/full     B's rows mapped onto A's columns; A's unaligned columns gapped
  ungapped_matched/full   same, but A's unaligned columns filled from B's intervening residues
  collage_matched/full    same as gapped, but only contiguous aligned blocks are copied
  unrelated               one global structurally unrelated donor, mapped as gapped

'matched' caps donor depth at A's own MSA depth; 'full' uses the donor's entire MSA.
A's own query sequence is always row 1 and is never modified. Insertions (lowercase in
A3M) are dropped, since they occupy no column in A. pairedMsa is emptied throughout, so
every condition -- the control included -- relies on the unpaired alignment alone.

  python3 msa_transplant_setup.py --n_pairs 10
  python3 msa_transplant_setup.py --n_pairs 10 --dry_run
"""
import os
import sys
import json
import csv
import glob
import shutil
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _paths

REPS = _paths.get("sabmark.reps", "SABMARK_REPS")
CN = _paths.get("sabmark.diffused", "SABMARK_DIFFUSED")
ALN = _paths.get("sabmark.alignments", "SABMARK_ALIGNMENTS")
OUT = _paths.get("sabmark.out", "SABMARK_OUT")
STATS = _paths.get("sabmark.stats", "SABMARK_STATS")
MIN_BLOCK = 3      # shortest contiguous aligned run kept in collage mode
MIN_ROW_RES = 10   # drop transplanted rows with fewer real residues than this


# ---------------------------------------------------------------- A3M helpers

def load_json(p):
    f = f"{REPS}/{p}/{p}_data.json"
    return json.load(open(f)) if os.path.exists(f) else None


def rows(msa):
    """A3M text -> [(header, aligned-only sequence)]; lowercase insertions dropped."""
    out, hdr, buf = [], None, []
    for line in msa.split("\n"):
        if line.startswith(">"):
            if hdr is not None:
                out.append((hdr, "".join(buf)))
            hdr, buf = line, []
        elif line:
            buf.append(line)
    if hdr is not None:
        out.append((hdr, "".join(buf)))
    return [(h, "".join(c for c in s if c.isupper() or c == "-")) for h, s in out]


def a3m(rs):
    return "\n".join(f"{h}\n{s}" for h, s in rs)


def read_ca(path):
    import gemmi
    st = gemmi.read_structure(path)
    best = []
    for ch in st[0]:
        xyz = [[a.pos.x, a.pos.y, a.pos.z] for r in ch for a in r if a.name.strip() == "CA"]
        best = xyz if len(xyz) > len(best) else best
    return np.array(best)


# ------------------------------------------------------------- row mapping

def blocks(al):
    """Contiguous runs of (i,j) advancing by one in both chains."""
    out, cur = [], [al[0]]
    for prev, nxt in zip(al, al[1:]):
        if nxt[0] == prev[0] + 1 and nxt[1] == prev[1] + 1:
            cur.append(nxt)
        else:
            out.append(cur)
            cur = [nxt]
    out.append(cur)
    return [b for b in out if len(b) >= MIN_BLOCK]


def map_row(seqB, al, LA, mode, blk=None):
    """One row of length LA built from donor row seqB under the given mode."""
    row = ["-"] * LA
    if mode == "collage":
        for b in (blk if blk is not None else blocks(al)):
            for i, j in b:
                if j < len(seqB):
                    row[i] = seqB[j]
        return "".join(row)

    for i, j in al:
        if j < len(seqB):
            row[i] = seqB[j]
    if mode == "gapped":
        return "".join(row)

    # ungapped: fill A's unaligned stretches from B's intervening residues
    for (i1, j1), (i2, j2) in zip(al, al[1:]):
        na, nb = i2 - i1 - 1, j2 - j1 - 1
        if na <= 0 or nb <= 0:
            continue
        src = [seqB[j] for j in range(j1 + 1, j2) if j < len(seqB)]
        nb = len(src)
        if nb > na:                       # trim the surplus from the middle
            k = na // 2
            src = src[:k] + src[nb - (na - k):]
        for off, c in enumerate(src):
            row[i1 + 1 + off] = c
    (i0, j0), (iN, jN) = al[0], al[-1]
    for off in range(1, min(i0, j0) + 1):          # N-terminal flank
        row[i0 - off] = seqB[j0 - off]
    for off in range(1, min(LA - 1 - iN, len(seqB) - 1 - jN) + 1):   # C-terminal flank
        row[iN + off] = seqB[jN + off]
    return "".join(row)


# ------------------------------------------------------------- condition builders

def base(dA, tag):
    d = json.loads(json.dumps(dA))
    d["name"] = tag
    d["sequences"][0]["protein"]["pairedMsa"] = ""
    return d


def transplant(dA, dB, al, mode, depth, tag):
    """A's JSON with its MSA replaced by B's rows mapped onto A's columns."""
    d = base(dA, tag)
    p = d["sequences"][0]["protein"]
    LA = len(p["sequence"])
    donor = rows(dB["sequences"][0]["protein"].get("unpairedMsa", ""))[1:]   # drop B's query
    if depth is not None:
        donor = donor[:depth]
    blk = blocks(al) if mode == "collage" else None
    own_q = rows(dA["sequences"][0]["protein"]["unpairedMsa"])[0]
    new = [own_q]
    for h, s in donor:
        r = map_row(s, al, LA, mode, blk)
        if sum(c != "-" for c in r) >= MIN_ROW_RES:
            new.append((f"{h.rstrip()}|from_{dB['name']}", r))
    p["unpairedMsa"] = a3m(new)
    return d, len(new) - 1


def own_aligned(dA, al, tag):
    """A's own MSA with every column outside the aligned set gapped."""
    d = base(dA, tag)
    p = d["sequences"][0]["protein"]
    keep = {i for i, _ in al}
    rs = rows(dA["sequences"][0]["protein"]["unpairedMsa"])
    new = [rs[0]]
    for h, s in rs[1:]:
        r = "".join(c if i in keep else "-" for i, c in enumerate(s))
        if sum(c != "-" for c in r) >= MIN_ROW_RES:
            new.append((h, r))
    p["unpairedMsa"] = a3m(new)
    return d, len(new) - 1


def write(d, tag, dry):
    if dry:
        return
    dd = f"{OUT}/{tag}"
    os.makedirs(dd, exist_ok=True)
    with open(f"{dd}/{tag}_data.json", "w") as f:
        json.dump(d, f, indent=2)


# ------------------------------------------------------------- pair selection

def tm_pair(X, Y):
    """TM-align score normalised by the shorter chain; used only for donor screening."""
    from tmtools import tm_align
    r = tm_align(X.astype(np.float64), Y.astype(np.float64), "A" * len(X), "A" * len(Y))
    return r.tm_norm_chain1 if len(X) <= len(Y) else r.tm_norm_chain2


def select(n_pairs):
    """One pair per group, preferring high alignment coverage of both chains."""
    cand = []
    for r in csv.DictReader(open(ALN)):
        pi, pj = r["domain_i"].replace(":", "_"), r["domain_j"].replace(":", "_")
        dI, dJ = load_json(pi), load_json(pj)
        if dI is None or dJ is None:
            continue
        al = [tuple(x) for x in json.loads(r["alignment_json"])]
        LI = len(dI["sequences"][0]["protein"]["sequence"])
        LJ = len(dJ["sequences"][0]["protein"]["sequence"])
        al = [(i, j) for i, j in al if i < LI and j < LJ]
        if len(al) < 30:
            continue
        cov = min(len(al) / LI, len(al) / LJ)
        cand.append(dict(group=r["group_id"], pi=pi, pj=pj, al=al, cov=cov,
                         ident=float(r["percent_identity"]), LI=LI, LJ=LJ))
    best = {}
    for c in cand:
        if c["group"] not in best or c["cov"] > best[c["group"]]["cov"]:
            best[c["group"]] = c
    return sorted(best.values(), key=lambda c: -c["cov"])[:n_pairs]


def pick_donor(pairs):
    """A protein with no structural relationship (TM < 0.3) to any selected protein."""
    used = {p for c in pairs for p in (c["pi"], c["pj"])}
    groups = {c["group"] for c in pairs}
    tgt = {p: read_ca(f"{CN}/{p}/CN.cif") for p in used if os.path.exists(f"{CN}/{p}/CN.cif")}
    best = None
    for f in sorted(glob.glob(f"{REPS}/group*/")):
        q = os.path.basename(f.rstrip("/"))
        if q in used or q.split("_")[0] in groups or not os.path.exists(f"{CN}/{q}/CN.cif"):
            continue
        if load_json(q) is None:
            continue
        X = read_ca(f"{CN}/{q}/CN.cif")
        if len(X) < 60:
            continue
        worst = max(tm_pair(X, Y) for Y in tgt.values())
        if best is None or worst < best[1]:
            best = (q, worst)
        if worst < 0.3:
            break
    return best


def index_align(LA, LD):
    n = min(LA, LD)
    return [(i, i) for i in range(n)]


# ------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pairs", type=int, default=10)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    pairs = select(a.n_pairs)
    print(f"selected {len(pairs)} pairs (one per group), coverage {pairs[-1]['cov']:.2f}-{pairs[0]['cov']:.2f}")
    for c in pairs:
        print(f"  {c['group']:9} {c['pi']:20} {c['pj']:20} L={c['LI']:4}/{c['LJ']:<4} "
              f"aligned={len(c['al']):4} cov={c['cov']:.2f} id={c['ident']:.1f}%")

    donor_name, donor_tm = pick_donor(pairs)
    dDon = load_json(donor_name)
    print(f"\nunrelated donor: {donor_name} (max TM to any selected protein {donor_tm:.3f})")
    if donor_tm >= 0.3:
        print("  WARNING: no candidate below TM 0.3; this is the least related available")

    if not a.dry_run:
        if os.path.exists(OUT):
            shutil.rmtree(OUT)
        os.makedirs(OUT)

    stats, n = [], 0
    for c in pairs:
        for A, B, al in ((c["pi"], c["pj"], c["al"]),
                         (c["pj"], c["pi"], [(j, i) for i, j in c["al"]])):
            dA, dB = load_json(A), load_json(B)
            own_depth = len(rows(dA["sequences"][0]["protein"]["unpairedMsa"])) - 1
            pre = f"{A}__from_{B}"

            d, k = own_aligned(dA, al, f"{pre}__alignedown")
            write(d, f"{pre}__alignedown", a.dry_run)
            stats.append(dict(target=A, donor=B, cond="alignedown", rows=k,
                              aligned=len(al), own_depth=own_depth)); n += 1

            for mode in ("gapped", "ungapped", "collage"):
                for lbl, dep in (("matched", own_depth), ("full", None)):
                    tag = f"{pre}__{mode}_{lbl}"
                    d, k = transplant(dA, dB, al, mode, dep, tag)
                    write(d, tag, a.dry_run)
                    stats.append(dict(target=A, donor=B, cond=f"{mode}_{lbl}", rows=k,
                                      aligned=len(al), own_depth=own_depth)); n += 1

            LA = len(dA["sequences"][0]["protein"]["sequence"])
            LD = len(dDon["sequences"][0]["protein"]["sequence"])
            tag = f"{pre}__unrelated"
            d, k = transplant(dA, dDon, index_align(LA, LD), "gapped", None, tag)
            write(d, tag, a.dry_run)
            stats.append(dict(target=A, donor=donor_name, cond="unrelated", rows=k,
                              aligned=min(LA, LD), own_depth=own_depth)); n += 1

    if not a.dry_run:
        with open(STATS, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
        print(f"\nwrote {n} inputs to {OUT}")
        print(f"stats -> {STATS}")
    else:
        print(f"\ndry run: {n} inputs would be written")

    import pandas as pd
    T = pd.DataFrame(stats)
    print("\nMSA rows per condition (median across the 20 ordered pairs):")
    print(T.groupby("cond")["rows"].median().round(0).to_string())


if __name__ == "__main__":
    main()
