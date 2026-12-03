#!/usr/bin/env python3
"""
af3_msa.py -- causal manipulation of the MSA itself.

WHY THIS IS DIFFERENT FROM THE ANCHOR WORK
------------------------------------------
af3_anchors.py edits the pair representation at checkpoint B. It answers "what
does the trunk do with the MSA's contribution once it exists". It cannot answer
"what in the alignment produced that contribution", because by checkpoint B the
alignment has already been read.

This script edits the ALIGNMENT, before AlphaFold sees it, and then lets the
whole model run untouched. No hook, no injection: the input is a different
FASTA and everything downstream is the model's own response to it. That makes
the intervention unambiguous and the causal claim clean.

The unit of intervention is the COLUMN, because a column is what coevolution is
computed over. Rows are also supported (depth, phylogenetic slices).

WHAT IT PRODUCES
----------------
A feature directory containing a modified <PROT>_data.json, ready for
run_af3_on_features.py. Nothing else. One invocation = one perturbed alignment.

    python3 af3_msa.py 7DBU --op gap --rule conserved --n 5 --out /tmp/x

COLUMN OPERATIONS  (--op)
    gap          selected columns -> '-' in every non-query row.
                 Removes the evolutionary signal at that position while leaving
                 the query residue intact. The cleanest "delete information".
    consensus    selected columns -> that column's consensus residue in every
                 non-query row. Keeps identity and burial, removes VARIATION.
                 Pairs with `gap` to separate "which residue is here" from
                 "how it varies".
    shuffle      permute the rows within each selected column independently.
                 Per-column composition and conservation are preserved EXACTLY;
                 only the pairing between columns is destroyed. This is the
                 coevolution-specific lesion, and it is the most interpretable
                 single experiment in this file.
    scramble     replace each selected column with independent draws from that
                 column's own frequencies. Like shuffle but also breaks the row
                 count structure; use shuffle unless you want the sloppier one.
    mutate       set selected columns to a fixed residue (--to, default S) in
                 every non-query row, and optionally in the query too
                 (--mutate-query). Directional: hydrophobic core -> serine is
                 the "unbury the core" experiment.
    swap         apply a residue-class mapping (--map polarize|hydrophobize|
                 charge) to selected columns.
    noise        with probability --p, replace each entry of a selected column
                 with a uniformly random amino acid. Graded version of scramble.

ROW OPERATIONS  (--op)
    depth        keep the query plus --n other rows (sampled, seeded).
    nearest      keep the query plus the --n rows most identical to it.
    farthest     keep the query plus the --n rows least identical to it.
                 nearest vs farthest at equal N is the phylogenetic-breadth
                 control: same depth, very different coevolutionary content.
    rowshuffle   permute every column independently across ALL columns. Total
                 coevolution ablation with all conservation preserved. This is
                 the ceiling of the `shuffle` experiment and should be run
                 first, since if it does nothing then no column-level shuffle
                 will do anything either.

    ctrl         no change at all, but re-emitted through the same parser. RUN
                 THIS. The parser drops lowercase insertion columns, so the
                 control is not bit-identical to the original input and every
                 comparison must be made against ctrl, not against the original
                 MSA run.

COLUMN SELECTION  (--rule), all restricted to real query positions
    conserved      lowest Shannon entropy
    hydrophobic    most hydrophobic query residue (Kyte-Doolittle)
    core           conserved AND hydrophobic AND buried -- the product of the
                   three z-scores. This is the "conserved hydrophobic core
                   residue" class you actually care about.
    buried         highest CA neighbour count in the predicted structure
    coevolving     highest APC-corrected MI, summed over partners
    contacts       most long-range native contacts
    exposed        ANTI-CONTROL: least buried. Same N, opposite class.
    random         CONTROL. Every rule above is meaningless without this at the
                   same N and several seeds.
    explicit       --cols 12,44,71 (1-based unless --zero-based)

    --n N          how many columns
    --setid K      a different equally-sized set drawn from the top 4N, so
                   "how many" separates from "which ones"
    --scan STRIDE  ignore --rule/--n and emit ONE perturbed alignment per
                   column at the given stride, for a per-position sensitivity
                   profile. Writes a manifest instead of a single dir.

Everything is seeded and every run prints the exact column list it used, so a
result can be traced to a residue set without re-deriving it.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _paths

AA = "ACDEFGHIKLMNPQRSTVWY"
AAG = AA + "-"
aa_idx = {c: i for i, c in enumerate(AAG)}
GAP = 20

# Kyte-Doolittle
KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                   1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
HYDROPHOBIC = set("AVILMFWCY")
AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
       "MSE"}

MAPS = {
    # hydrophobic -> small polar: removes the core without adding charge
    "polarize": {c: "S" for c in "AVILMFWCY"},
    # polar/charged -> leucine: adds a core where there was none
    "hydrophobize": {c: "L" for c in "DEKRNQSTH"},
    # hydrophobic -> glutamate: the harshest version, used by the gating-residue
    # literature (L64E in KaiB, L142S in RfaH)
    "charge": {c: "E" for c in "AVILMFWCY"},
}

LONG_SEP = 24
CONTACT_THRESH = 8.0

DEF_REPS = _paths.cohort("novel", "reps", "AF3_REPS_MSA", required=False)
DEF_DIFF = _paths.cohort("novel", "diffused", "AF3_DIFFUSED_DIR",
                         required=False)


# ------------------------------------------------------------------ alignment
def find_data_json(prot, reps):
    for root in (os.path.join(reps, prot), os.path.join(reps, "_nomsa", prot)):
        h = glob.glob(os.path.join(root, "*_data.json"))
        if h:
            return h[0]
    raise SystemExit(f"no *_data.json for {prot} under {reps}")


def parse_a3m(text):
    """-> (headers, aligned_rows).  Lowercase insertion columns are dropped, so
    every row has the same length as the query."""
    heads, seqs, cur, h = [], [], [], None
    for line in text.strip().split("\n"):
        line = line.rstrip()
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur)); cur = []
            heads.append(line); h = line
        elif line:
            cur.append(line)
    if cur:
        seqs.append("".join(cur))
    if h is None or len(heads) != len(seqs):
        raise SystemExit("malformed MSA block")
    rows = ["".join(c for c in s if not c.islower()) for s in seqs]
    L0 = len(rows[0])
    keep = [i for i, r in enumerate(rows) if len(r) == L0]
    return [heads[i] for i in keep], [rows[i] for i in keep]


def emit_a3m(heads, rows):
    return "\n".join(f"{h}\n{r}" for h, r in zip(heads, rows)) + "\n"


def to_int(rows):
    return np.asarray([[aa_idx.get(c.upper(), GAP) for c in r] for r in rows],
                      np.int8)


def get_msa_block(data):
    """-> (seq_entry, which) for the first protein chain carrying an unpaired MSA."""
    for se in data.get("sequences", []):
        pr = se.get("protein")
        if pr and pr.get("unpairedMsa"):
            return pr
    raise SystemExit("no protein chain with unpairedMsa")


# ------------------------------------------------------------------ structure
def read_ca(path):
    import gemmi
    st = gemmi.read_structure(str(path))
    best = None
    for ch in st[0]:
        xyz = []
        for r in ch:
            if r.name.upper() not in AA3:
                continue
            for a in r:
                if a.name.strip() == "CA":
                    xyz.append((a.pos.x, a.pos.y, a.pos.z))
                    break
        if best is None or len(xyz) > len(best):
            best = xyz
    return np.asarray(best, np.float32) if best else None


def burial_and_contacts(prot, L, diffdir):
    ca = read_ca(os.path.join(diffdir, prot, "CN.cif"))
    bur = np.zeros(L); lrc = np.zeros(L)
    if ca is None:
        print("[msa] WARNING no CN.cif; burial/contact rules unavailable")
        return bur, lrc
    ca = ca[:L]
    n = len(ca)
    D = np.linalg.norm(ca[:, None] - ca[None], axis=-1)
    sep = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    bur[:n] = (D < 10.0).sum(1) - 1
    lrc[:n] = ((D < CONTACT_THRESH) & (sep >= LONG_SEP)).sum(1)
    return bur, lrc


# ------------------------------------------------------------------ statistics
def entropy(m):
    L = m.shape[1]
    out = np.full(L, np.log(len(AAG)), np.float32)
    for j in range(L):
        col = m[:, j]; col = col[col != GAP]
        if len(col) < 2:
            continue
        f = np.bincount(col, minlength=len(AAG)) / len(col)
        f = f[f > 0]
        out[j] = -(f * np.log(f)).sum()
    return out


def apc_mi(m, seed=0, cap=2000):
    if m.shape[0] > cap:
        m = m[np.random.default_rng(seed).choice(m.shape[0], cap, replace=False)]
    N, L = m.shape
    q = len(AAG)
    oh = np.zeros((N, L, q), np.float32)
    oh[np.arange(N)[:, None], np.arange(L)[None, :], m] = 1.0
    f = oh.mean(0)
    flat = oh.reshape(N, L * q)
    j = ((flat.T @ flat) / N).reshape(L, q, L, q)
    ind = f[:, :, None, None] * f[None, None, :, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = j * np.log((j + 1e-9) / (ind + 1e-9))
    MI = np.where(j > 0, t, 0.0).sum(axis=(1, 3)).astype(np.float32)
    np.fill_diagonal(MI, 0.0)
    mi_ = MI.mean(1)
    MI = MI - np.outer(mi_, mi_) / (MI.mean() + 1e-9)
    np.fill_diagonal(MI, 0.0)
    return MI


def z(x):
    x = np.asarray(x, np.float64)
    s = x.std()
    return (x - x.mean()) / (s + 1e-9)


# ------------------------------------------------------------------ selection
def select_columns(rule, n, m, query, prot, args, rng):
    L = m.shape[1]
    real = np.array([c != "-" for c in query])
    if rule == "explicit":
        off = 0 if args.zero_based else 1
        return np.array(sorted(int(c) - off for c in args.cols.split(",")))
    if rule == "random":
        sc = rng.random(L)
    elif rule == "conserved":
        sc = -entropy(m)
    elif rule == "hydrophobic":
        sc = np.array([KD.get(c.upper(), -9.0) for c in query])
    elif rule == "coevolving":
        sc = apc_mi(m, args.seed).sum(1)
    elif rule in ("buried", "exposed", "contacts", "core"):
        bur, lrc = burial_and_contacts(prot, L, args.diffused_dir)
        if rule == "buried":
            sc = bur
        elif rule == "exposed":
            sc = -bur
        elif rule == "contacts":
            sc = lrc
        else:
            hyd = np.array([KD.get(c.upper(), -9.0) for c in query])
            sc = z(-entropy(m)) + z(hyd) + z(bur)
    else:
        raise SystemExit(f"unknown rule {rule}")
    sc = np.where(real, sc, -np.inf)
    order = np.argsort(np.where(np.isfinite(sc), sc, -np.inf))[::-1]
    if args.setid > 0:
        pool = order[:max(4 * n, n)]
        pool = pool[np.isfinite(sc[pool])]
        return np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
    return np.sort(order[:n])


# ------------------------------------------------------------------ operations
def col_freqs(m, j):
    col = m[:, j]; col = col[col != GAP]
    if len(col) == 0:
        return None
    f = np.bincount(col, minlength=len(AAG)).astype(np.float64)
    return f / f.sum()


def apply_op(rows, m, cols, args, rng):
    """rows: list of aligned strings. Returns new rows + a description."""
    grid = np.array([list(r) for r in rows], dtype="<U1")
    q0 = 0                       # query is row 0 by AF3 convention
    body = np.arange(1, grid.shape[0]) if args.keep_query else np.arange(grid.shape[0])
    op = args.op
    desc = op

    if op == "ctrl":
        pass

    elif op == "gap":
        for j in cols:
            grid[body, j] = "-"

    elif op == "consensus":
        for j in cols:
            f = col_freqs(m, j)
            if f is None:
                continue
            grid[body, j] = AAG[int(np.argmax(f))]

    elif op == "shuffle":
        for j in cols:
            grid[body, j] = rng.permutation(grid[body, j])
        desc = "shuffle(within-column, coevolution only)"

    elif op == "rowshuffle":
        for j in range(grid.shape[1]):
            grid[body, j] = rng.permutation(grid[body, j])
        desc = "rowshuffle(all columns, total coevolution ablation)"

    elif op == "scramble":
        for j in cols:
            f = col_freqs(m, j)
            if f is None:
                continue
            draw = rng.choice(len(AAG), size=len(body), p=f)
            grid[body, j] = [AAG[d] for d in draw]

    elif op == "noise":
        for j in cols:
            hit = rng.random(len(body)) < args.p
            idx = body[hit]
            if len(idx):
                grid[idx, j] = [AA[k] for k in rng.integers(0, len(AA), len(idx))]
        desc = f"noise(p={args.p})"

    elif op == "mutate":
        for j in cols:
            grid[body, j] = args.to
            if args.mutate_query:
                grid[q0, j] = args.to
        desc = f"mutate->{args.to}" + (" (query too)" if args.mutate_query else "")

    elif op == "swap":
        mp = MAPS[args.map]
        for j in cols:
            for i in body:
                c = grid[i, j].upper()
                if c in mp:
                    grid[i, j] = mp[c]
            if args.mutate_query:
                c = grid[q0, j].upper()
                if c in mp:
                    grid[q0, j] = mp[c]
        desc = f"swap({args.map})"

    elif op in ("depth", "nearest", "farthest"):
        n_keep = min(args.n, grid.shape[0] - 1)
        if op == "depth":
            pick = rng.choice(np.arange(1, grid.shape[0]), size=n_keep, replace=False)
        else:
            q = m[0]
            ident = (m[1:] == q[None, :]).mean(1)
            order = np.argsort(ident)[::-1] + 1
            pick = order[:n_keep] if op == "nearest" else order[::-1][:n_keep]
        keep = np.concatenate([[0], np.sort(pick)])
        return [rows[i] for i in keep], f"{op}(N={n_keep})", keep

    else:
        raise SystemExit(f"unknown op {op}")

    return ["".join(r) for r in grid], desc, None


# ------------------------------------------------------------------ writing
def write_feature_dir(src_json, prot, new_msa, outdir, drop_templates):
    data = json.load(open(src_json))
    pr = get_msa_block(data)
    pr["unpairedMsa"] = new_msa
    if pr.get("pairedMsa"):
        pr["pairedMsa"] = ""
    if drop_templates:
        pr["templates"] = []
    # keep the query sequence field consistent with row 0 of the new alignment
    row0 = new_msa.strip().split("\n")[1]
    pr["sequence"] = row0.replace("-", "")
    d = os.path.join(outdir, prot)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, f"{prot}_data.json")
    json.dump(data, open(dst, "w"))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protein")
    ap.add_argument("--op", required=True)
    ap.add_argument("--rule", default="random")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--cols", default="")
    ap.add_argument("--zero-based", action="store_true")
    ap.add_argument("--setid", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--to", default="S")
    ap.add_argument("--map", default="polarize", choices=sorted(MAPS))
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--mutate-query", action="store_true")
    ap.add_argument("--keep-query", type=int, default=1,
                    help="1 = never touch row 0 unless --mutate-query")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", default=os.environ.get("AF3_REPS_MSA", DEF_REPS))
    ap.add_argument("--diffused-dir",
                    default=os.environ.get("AF3_DIFFUSED_DIR", DEF_DIFF))
    ap.add_argument("--keep-templates", action="store_true",
                    help="templates leak structure; dropped by default")
    ap.add_argument("--scan", type=int, default=0)
    ap.add_argument("--depth", type=int, default=0,
                    help="if >0, first subsample the MSA to the query plus this "
                         "many rows, THEN apply the column op. Lets one call do "
                         "'10 sequences, then gap the conserved columns'. The "
                         "subsample is seeded so it is reproducible and, for a "
                         "fixed seed, is a strict subset as depth grows.")
    args = ap.parse_args()
    args.keep_query = bool(args.keep_query)
    if args.cols:
        args.rule = "explicit"

    prot = args.protein
    src = find_data_json(prot, args.reps)
    data = json.load(open(src))
    heads, rows = parse_a3m(get_msa_block(data)["unpairedMsa"])
    m = to_int(rows)
    query = rows[0]
    L = m.shape[1]
    n_real = sum(c != "-" for c in query)
    print(f"[msa] {prot}: {m.shape[0]} rows x {L} columns, "
          f"{n_real} real query positions, source {os.path.basename(src)}")
    if n_real != L:
        print("[msa] NOTE query has gaps; column index != residue index")

    rng = np.random.default_rng(args.seed + 1009 * args.setid)

    # optional depth pre-filter: subsample rows FIRST, then the column op runs on
    # the shallow alignment. Deterministic sort by a seeded key so smaller depths
    # are strict subsets of larger ones (same discipline as the paper's
    # phylogenetic subsampling).
    if args.depth and args.depth < m.shape[0] - 1:
        order = np.random.default_rng(args.seed).permutation(
            np.arange(1, m.shape[0]))
        keep = np.concatenate([[0], np.sort(order[:args.depth])])
        heads = [heads[i] for i in keep]
        rows = [rows[i] for i in keep]
        m = m[keep]
        print(f"[msa] depth pre-filter: kept query + {args.depth} rows "
              f"({m.shape[0]} total) before op={args.op}")

    if args.scan:
        real = [j for j in range(L) if query[j] != "-"][::args.scan]
        man = []
        for j in real:
            r2 = np.random.default_rng(args.seed + j)
            new, desc, _ = apply_op(rows, m, np.array([j]), args, r2)
            d = os.path.join(args.out, f"scan_{args.op}_{j:04d}")
            write_feature_dir(src, prot, emit_a3m(heads, new), d,
                              not args.keep_templates)
            man.append(dict(col=int(j), residue=query[j], dir=d))
        os.makedirs(args.out, exist_ok=True)
        mf = os.path.join(args.out, "scan_manifest.json")
        json.dump(dict(protein=prot, op=args.op, stride=args.scan,
                       entries=man), open(mf, "w"), indent=1)
        print(f"[msa] scan: {len(man)} alignments -> {args.out}")
        print(f"[msa] manifest {mf}")
        return

    if args.op in ("depth", "nearest", "farthest", "rowshuffle", "ctrl"):
        cols = np.array([], int)
    else:
        cols = select_columns(args.rule, args.n, m, query, prot, args, rng)

    new, desc, kept = apply_op(rows, m, cols, args, rng)
    if kept is not None:
        heads2 = [heads[i] for i in kept]
    else:
        heads2 = heads

    dst = write_feature_dir(src, prot, emit_a3m(heads2, new), args.out,
                            not args.keep_templates)

    sel = [(int(j) + 1, query[j]) for j in cols]
    print(f"[msa] op={desc} rule={args.rule} n={len(cols)} set={args.setid} "
          f"seed={args.seed}")
    print(f"[msa] columns(1-based,residue)={sel}")
    print(f"[msa] rows {len(new)} x {len(new[0])} -> {dst}")
    meta = dict(protein=prot, op=args.op, desc=desc, rule=args.rule,
                depth=args.depth,
                n=int(len(cols)), setid=args.setid, seed=args.seed,
                columns_zero_based=[int(j) for j in cols],
                residues=[query[j] for j in cols],
                rows=len(new), cols=len(new[0]),
                to=args.to, map=args.map, p=args.p,
                mutate_query=bool(args.mutate_query))
    json.dump(meta, open(os.path.join(args.out, "msa_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()