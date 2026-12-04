#!/usr/bin/env python3
"""
foldseek_register.py -- obtain transplant registers from Foldseek instead of TM-align,
and measure how far they fall from the true structural alignment.

Three subcommands, meant to be run in order:

  encode    build a Foldseek database from structures, or from sequence alone via
            ProstT5 (predicted 3Di). The sequence-only path is what makes the orphan
            case work; the structure path is used for the diagnostic rungs.

  search    all-vs-all (or query-vs-target) Foldseek search with the donor-admissibility
            filters applied, emitting one accepted donor per target plus the complete
            funnel (how many targets got any hit, how many survived each filter).

  compare   residue-level agreement between a Foldseek register and a reference
            register (TM-align / SABmark correspondences). Reports the offset
            distribution, which is the input to register_jitter.py.

No AF3 and no GPU except for ProstT5 encoding. Run this before spending allocation.

Register ladder this supports (each rung is the same transplant, different (i,j)):

  rung 0  the reference alignment                        the published register
  rung 1  TM-align (--alignment-type 1) on good coords   cost of the aligner alone
  rung 1b 3Di+AA (--alignment-type 2) on good coords     + cost of the alphabet
  rung 2  3Di+AA on the target's no-MSA AF3 model        the predict-then-align route
  rung 3  ProstT5 3Di from sequence (--query-fasta)      fully sequence-only

Foldseek's --alignment-type is 0 = 3Di, 1 = TM-align, 2 = 3Di+AA local (its default).
Rungs 2 and 3 cannot use 1: TM-align needs query coordinates.

Rung 2 is non-circular: the no-MSA prediction never saw an alignment, so using it to
retrieve a donor does not smuggle the target's homology search back in.

Requires: foldseek on PATH. For --prostt5, torch + transformers + the Rostlab/ProstT5
weights. Biopython optional (falls back to a plain Needleman-Wunsch for identity).
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

# --------------------------------------------------------------------------- #
# shared I/O
# --------------------------------------------------------------------------- #

GAPS = set("-.")


def ungap(seq):
    """A3M convention: uppercase and '-' are match states, lowercase are insertions."""
    return "".join(c for c in seq if c.isupper() or c == "-").replace("-", "")


def read_pairs(path):
    """TSV of target<TAB>donor (header optional). Returns a list of (target, donor)."""
    pairs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 2:
                continue
            if parts[0].lower() in ("target", "query", "a"):
                continue
            pairs.append((parts[0], parts[1]))
    return pairs


def read_fasta(path):
    """id -> sequence. Used for donor databases that have no AF3 json layout."""
    seqs, name = {}, None
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith(">"):
                name = ln[1:].split()[0]
                seqs[name] = ""
            elif ln and name:
                seqs[name] += ln
    return seqs


def read_register(path):
    """
    Register file: TSV with columns target, donor, i, j  (0-based residue indices,
    i into the target chain, j into the donor chain). Returns {(t,d): [(i,j), ...]}.
    """
    reg = defaultdict(list)
    with open(path) as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        for row in rdr:
            reg[(row["target"], row["donor"])].append((int(row["i"]), int(row["j"])))
    for k in reg:
        reg[k].sort()
    return dict(reg)


def write_register(path, reg):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["target", "donor", "i", "j"])
        for (t, d), pairs in sorted(reg.items()):
            for i, j in pairs:
                w.writerow([t, d, i, j])


def load_query_from_json(json_path):
    """AF3 input json -> (query sequence, number of unpaired MSA rows)."""
    with open(json_path) as fh:
        data = json.load(fh)
    prot = data["sequences"][0]["protein"]
    query = prot["sequence"]
    msa = prot.get("unpairedMsa") or ""
    # Count records, not lines: a3m sequences may be wrapped.
    n = sum(1 for ln in msa.splitlines() if ln.startswith(">"))
    return query, n


def msa_rows_from_json(json_path):
    with open(json_path) as fh:
        data = json.load(fh)
    msa = data["sequences"][0]["protein"].get("unpairedMsa") or ""
    out, cur = [], []
    for ln in msa.splitlines():
        if ln.startswith(">"):
            if cur:
                out.append("".join(cur))
                cur = []
        elif ln:
            cur.append(ln)
    if cur:
        out.append("".join(cur))
    return out


# --------------------------------------------------------------------------- #
# sequence identity (same convention as msa_overlap.py: global alignment, not difflib)
# --------------------------------------------------------------------------- #

def _make_aligner():
    try:
        from Bio import Align
        from Bio.Align import substitution_matrices
        al = Align.PairwiseAligner()
        al.mode = "global"
        al.substitution_matrix = substitution_matrices.load("BLOSUM62")
        al.open_gap_score = -11
        al.extend_gap_score = -1
        return al
    except Exception:
        return None


_ALIGNER = None


def percent_identity(a, b):
    """Matched residues over aligned columns from a global alignment."""
    global _ALIGNER
    if not a or not b:
        return 0.0
    if _ALIGNER is None:
        _ALIGNER = _make_aligner()
    if _ALIGNER is not None:
        try:
            aln = _ALIGNER.align(a, b)[0]
            s1, s2 = str(aln[0]), str(aln[1])
            cols = [(x, y) for x, y in zip(s1, s2) if x != "-" and y != "-"]
            if not cols:
                return 0.0
            return sum(1 for x, y in cols if x == y) / len(cols)
        except Exception:
            pass
    return _nw_identity(a, b)


def _nw_identity(a, b, match=1, mismatch=-1, gap=-2):
    n, m = len(a), len(b)
    prev = [gap * j for j in range(m + 1)]
    ptr = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        ptr[0][j] = 2
    for i in range(1, n + 1):
        cur = [gap * i] + [0] * m
        ptr[i][0] = 1
        for j in range(1, m + 1):
            d = prev[j - 1] + (match if a[i - 1] == b[j - 1] else mismatch)
            u = prev[j] + gap
            l = cur[j - 1] + gap
            best = max(d, u, l)
            cur[j] = best
            ptr[i][j] = 0 if best == d else (1 if best == u else 2)
        prev = cur
    i, j, same, cols = n, m, 0, 0
    while i > 0 or j > 0:
        p = ptr[i][j]
        if p == 0 and i > 0 and j > 0:
            cols += 1
            same += a[i - 1] == b[j - 1]
            i, j = i - 1, j - 1
        elif p == 1 and i > 0:
            i -= 1
        else:
            j -= 1
    return same / cols if cols else 0.0


# --------------------------------------------------------------------------- #
# encode
# --------------------------------------------------------------------------- #

def run(cmd, **kw):
    print("+", " ".join(cmd), file=sys.stderr)
    return subprocess.run(cmd, check=True, **kw)


def cmd_encode(args):
    os.makedirs(os.path.dirname(os.path.abspath(args.db)) or ".", exist_ok=True)

    if args.prostt5:
        # Builds a 3Di db from sequence. USEFUL ONLY FOR INSPECTING THE PREDICTED
        # 3Di (e.g. per-residue accuracy against convert2fasta of a structure db's
        # _ss): the resulting db has no _ca sub-database, so searching it fails with
        # "No datafile could be found for <db>_ca". To SEARCH from sequence, use
        # `search --query-fasta ... --prostt5 ...` instead.
        #
        # NOTE ON LEAKAGE: ProstT5 is a ProtT5 fine-tune over an AFDB snapshot
        # (UniProtKB clustered at 50% identity, ~17M high-confidence models), so it
        # does have a real data cutoff, unlike foldseek itself. Check each target
        # against that snapshot rather than assuming. The exposure is mild either
        # way -- it predicts local geometry, not an alignment.
        cmd = ["foldseek", "createdb", args.fasta, args.db,
               "--prostt5-model", args.prostt5]
        if args.gpu:
            cmd += ["--gpu", "1"]
        run(cmd)
    else:
        # Structure path. Point --structures at experimental CIFs (rung 1) or at the
        # no-MSA AF3 predictions (rung 2).
        run(["foldseek", "createdb", args.structures, args.db])

    print(f"database written to {args.db}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #

# alntmscore requires Calpha coordinates for BOTH sides, so it is omitted whenever
# the query is sequence-only. Everything the register needs (qaln/taln/qstart/tstart)
# is present either way.
BASE_FORMAT_FIELDS = [
    "query", "target", "fident", "alnlen", "mismatch", "gapopen",
    "qstart", "qend", "tstart", "tend", "evalue", "bits",
    "qaln", "taln", "qlen", "tlen",
]
FORMAT_FIELDS = BASE_FORMAT_FIELDS[:-2] + ["alntmscore"] + BASE_FORMAT_FIELDS[-2:]


def parse_aln_to_register(qaln, taln, qstart, tstart):
    """
    Walk the aligned strings, consuming one residue per non-gap character, and emit
    0-based (i, j) residue correspondences. foldseek's qstart/tstart are 1-based.
    """
    i = qstart - 1
    j = tstart - 1
    pairs = []
    for qc, tc in zip(qaln, taln):
        q_gap = qc in GAPS
        t_gap = tc in GAPS
        if not q_gap and not t_gap:
            pairs.append((i, j))
        if not q_gap:
            i += 1
        if not t_gap:
            j += 1
    return pairs


def cmd_search(args):
    global _JSON_GLOB
    _JSON_GLOB = args.json_glob
    tmp = args.tmp or (args.out + "_tmp")
    raw = args.out + ".raw.tsv"

    seq_only = bool(args.query_fasta)

    if seq_only:
        # Sequence-only (ProstT5). The FASTA goes straight to easy-search with
        # --prostt5-model: Foldseek then builds and manages its own intermediates.
        # Pre-building the query db with `createdb --prostt5-model` does NOT work
        # here, because that db has no _ca sub-database and the alignment module
        # demands one.
        if not args.prostt5:
            sys.exit("--query-fasta requires --prostt5 (path to the ProstT5 weights)")
        if args.alignment_type == 1:
            sys.exit("--alignment-type 1 is TM-align, which needs query coordinates; "
                     "use 0 (3Di) or 2 (3Di+AA) with --query-fasta")
        fields = BASE_FORMAT_FIELDS
        cmd = ["foldseek", "easy-search", args.query_fasta, args.target_db, raw, tmp,
               "--prostt5-model", args.prostt5]
    else:
        if not args.query_db:
            sys.exit("pass either --query-db (structures) or --query-fasta (sequences)")
        fields = FORMAT_FIELDS if args.alignment_type == 1 else BASE_FORMAT_FIELDS
        cmd = ["foldseek", "easy-search" if args.easy else "search",
               args.query_db, args.target_db, raw, tmp]

    cmd += [
        "--format-output", ",".join(fields),
        "--format-mode", "4",
        "-e", str(args.evalue),
        "--max-seqs", str(args.max_seqs),
        "--alignment-type", str(args.alignment_type),
        "--threads", str(args.threads),
    ]
    run(cmd)

    # --- load sequences for the identity filter -----------------------------
    # Sources: a query fasta, a query-sequence fasta (for a STRUCTURE query whose
    # sequences live in a fasta), the target/donor fasta, then AF3 json. A donor
    # database such as AFDB/Swiss-Prot has no json layout, so without a fasta the
    # identity filter would silently pass everything -- the one filter this
    # experiment cannot do without.
    #
    # These are read BEFORE any hit name is parsed, because their ids are what
    # disambiguate foldseek's "<id>.cif_<chain>" naming.
    global _NAME_SET
    seqs = {}
    msa_sets = {}

    for fa in (args.query_fasta, args.query_seq_fasta, args.target_fasta):
        if fa and os.path.exists(fa):
            got = read_fasta(fa)
            seqs.update(got)
            _NAME_SET |= set(got)
    if _NAME_SET:
        print(f"known ids from fasta: {len(_NAME_SET)}", file=sys.stderr)
    _NAME_CACHE.clear()

    present = set(_names_in(raw))

    if args.json_glob:
        for name in present:
            jp = args.json_glob.format(id=name)
            if os.path.exists(jp):
                q, _ = load_query_from_json(jp)
                seqs[name] = q
                if args.check_msa_overlap:
                    msa_sets[name] = {ungap(r) for r in msa_rows_from_json(jp)}

    missing_seq = len(present - set(seqs))
    if missing_seq:
        print(f"NOTE: no sequence for {missing_seq} of {len(present)} names; "
              f"their identity could not be computed"
              + (" (they are REJECTED, --require-identity)" if args.require_identity
                 else " (they PASS the identity filter unchecked -- pass "
                      "--target-fasta and/or --require-identity)"),
              file=sys.stderr)

    depth_table = {}
    if args.donor_depth_table and os.path.exists(args.donor_depth_table):
        for ln in open(args.donor_depth_table):
            f = ln.split()
            if len(f) >= 2:
                try:
                    depth_table[f[0]] = int(f[1])
                except ValueError:
                    pass
        print(f"donor depth table: {len(depth_table)} entries",
              file=sys.stderr)

    funnel = Counter()
    per_target_hits = Counter()
    accepted = {}
    reg = {}
    rejected_rows = []

    with open(raw) as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        rows = list(rdr)

    for row in rows:
        q = _basename(row["query"])
        t = _basename(row["target"])
        per_target_hits[q] += 1

    for row in rows:
        q = _basename(row["query"])
        t = _basename(row["target"])
        funnel["hits_total"] += 1

        if q == t:
            funnel["rejected_self"] += 1
            continue

        tm = _f(row.get("alntmscore"))
        if tm is not None and tm < args.min_tm:
            funnel["rejected_low_tm"] += 1
            continue

        # Sequence identity bound. The point of the whole experiment is that the
        # donor could NOT have been retrieved by the target's own homology search,
        # so an admissible donor is structurally similar and sequentially distant.
        ident = None
        if args.identity_mode == "none":
            pass
        elif args.identity_mode == "fident":
            ident = _f(row.get("fident"))
            if ident is None or ident > args.max_identity:
                funnel["rejected_high_identity"] += 1
                rejected_rows.append((q, t, "fident", str(ident)))
                continue
        elif q in seqs and t in seqs:
            ident = percent_identity(seqs[q], seqs[t])
            if ident > args.max_identity:
                funnel["rejected_high_identity"] += 1
                rejected_rows.append((q, t, "identity", f"{ident:.3f}"))
                continue
        elif args.require_identity:
            funnel["rejected_no_sequence"] += 1
            continue

        # Disjointness. Same control as the paper: if the two alignments share
        # sequences, the donor's information was reachable from the target already.
        shared = None
        if args.check_msa_overlap and q in msa_sets and t in msa_sets:
            shared = len(msa_sets[q] & msa_sets[t])
            if shared > args.max_shared:
                funnel["rejected_msa_overlap"] += 1
                rejected_rows.append((q, t, "msa_overlap", str(shared)))
                continue

        # Donor must be worth borrowing from. Depth comes from an AF3 json when one
        # exists, otherwise from --donor-depth-table (a TSV of id<TAB>rows), which is
        # how a Swiss-Prot donor pool supplies it.
        donor_depth = None
        if t in depth_table:
            donor_depth = depth_table[t]
        elif args.json_glob:
            jp = args.json_glob.format(id=t)
            if os.path.exists(jp):
                _, donor_depth = load_query_from_json(jp)
        if donor_depth is not None and donor_depth < args.min_donor_depth:
            funnel["rejected_shallow_donor"] += 1
            continue

        pairs = parse_aln_to_register(
            row["qaln"], row["taln"], int(row["qstart"]), int(row["tstart"])
        )
        if len(pairs) < args.min_aligned:
            funnel["rejected_short_alignment"] += 1
            continue

        funnel["accepted"] += 1
        # keep the best-scoring admissible donor per target (rows arrive sorted)
        if q not in accepted:
            accepted[q] = {
                "target": q, "donor": t,
                "fident": row.get("fident"), "identity": ident,
                "alntmscore": tm, "evalue": row.get("evalue"),
                "bits": row.get("bits"), "aligned": len(pairs),
                "qlen": row.get("qlen"), "tlen": row.get("tlen"),
                "coverage": len(pairs) / float(row["qlen"]) if row.get("qlen") else None,
                "shared_msa_rows": shared, "donor_msa_rows": donor_depth,
                "rank_among_hits": per_target_hits[q],
            }
            reg[(q, t)] = pairs

    # --- outputs ------------------------------------------------------------
    with open(args.out, "w", newline="") as fh:
        cols = ["target", "donor", "fident", "identity", "alntmscore", "evalue",
                "bits", "aligned", "qlen", "tlen", "coverage", "shared_msa_rows",
                "donor_msa_rows", "rank_among_hits"]
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for r in accepted.values():
            w.writerow(r)

    write_register(args.out + ".register.tsv", reg)

    if rejected_rows:
        with open(args.out + ".rejected.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["target", "donor", "reason", "value"])
            w.writerows(rejected_rows)

    # --- the funnel. Report this, not just the successes. Conditioning on
    # "foldseek found a good donor" would inflate every downstream number.
    queries = {_basename(r["query"]) for r in rows}
    print("\n--- retrieval funnel ---", file=sys.stderr)
    print(f"queries with at least one hit : {len(queries)}", file=sys.stderr)
    print(f"queries with a usable donor   : {len(accepted)}", file=sys.stderr)
    for k in ["hits_total", "rejected_self", "rejected_low_tm",
              "rejected_high_identity", "rejected_no_sequence",
              "rejected_msa_overlap", "rejected_shallow_donor",
              "rejected_short_alignment", "accepted"]:
        if funnel[k]:
            print(f"  {k:28s} {funnel[k]}", file=sys.stderr)
    if accepted:
        covs = sorted(r["coverage"] for r in accepted.values() if r["coverage"])
        ids = sorted(r["identity"] for r in accepted.values() if r["identity"] is not None)
        if covs:
            print(f"  median donor coverage        {covs[len(covs)//2]:.3f}", file=sys.stderr)
        if ids:
            print(f"  median donor identity        {ids[len(ids)//2]:.3f}", file=sys.stderr)
    print(f"\nwrote {args.out} and {args.out}.register.tsv", file=sys.stderr)


def _names_in(path):
    with open(path) as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        for row in rdr:
            yield _basename(row["query"])
            yield _basename(row["target"])


_NAME_CACHE = {}
_JSON_GLOB = None
_NAME_SET = set()      # ids known from fastas; resolved against before the json glob


_EXT_RE = re.compile(
    r"^(?P<stem>.+?)"
    r"(?P<ext>\.(?:cif|pdb|mmcif|ent|bcif)(?:\.gz)?)?"
    r"(?P<chain>_[A-Za-z0-9]{1,4})?$"
)


def _basename(name):
    """
    Foldseek labels an entry '<file>_<chain>', so a structure db yields names like
    'd1evha_.pdb_A', and AF3 writes multi-character chain ids ('_AAA'). But SABmark
    domain identifiers END in an underscore ('group131_d1evha_'), so stripping a
    trailing '_X' unconditionally mangles them. Generate the plausible stems and
    keep whichever resolves against the json layout; with no layout to check,
    prefer the longest form that at least has its file extension removed.
    """
    if name in _NAME_CACHE:
        return _NAME_CACHE[name]

    base = os.path.basename(name)
    m = _EXT_RE.match(base)
    stem = m.group("stem") if m else base
    chain = (m.group("chain") or "") if m else ""
    ext = (m.group("ext") or "") if m else ""

    # Longest first: an extension is always noise, a chain suffix may not be.
    candidates = []
    for c in (stem + chain, stem):
        if c and c not in candidates:
            candidates.append(c)
    if not ext and base not in candidates:
        candidates.insert(0, base)

    chosen = candidates[0]
    resolved = False
    # A structure db yields "<id>.cif_A", and an id that itself ends in "_<char>"
    # (SABmark domains, or a target named "<entry>_<chain>") makes the chain suffix
    # ambiguous. Prefer whichever candidate is an id we actually know about.
    for c in candidates:
        if c in _NAME_SET:
            chosen = c
            resolved = True
            break
    if not resolved and _JSON_GLOB:
        for c in candidates:
            if os.path.exists(_JSON_GLOB.format(id=c)):
                chosen = c
                break

    _NAME_CACHE[name] = chosen
    return chosen


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None



# --------------------------------------------------------------------------- #
# pairreg -- registers for a GIVEN pair list, bypassing donor selection
# --------------------------------------------------------------------------- #

def cmd_pairreg(args):
    """
    Pull foldseek's alignment for each pair in --pairs out of an existing raw hit
    table, so register accuracy is measured on the same pairs the paper used rather
    than on whichever donor foldseek ranked first. Donor admissibility is irrelevant
    here: the pairs are already chosen.

    Keeps the best-scoring row per ordered pair (by bits, then alntmscore).
    """
    global _JSON_GLOB
    _JSON_GLOB = args.json_glob

    wanted = set(read_pairs(args.pairs))
    if args.both_directions:
        wanted |= {(d, t) for t, d in wanted}

    best = {}
    with open(args.raw) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            key = (_basename(row["query"]), _basename(row["target"]))
            if key not in wanted:
                continue
            score = (_f(row.get("bits")) or 0.0, _f(row.get("alntmscore")) or 0.0)
            if key not in best or score > best[key][0]:
                best[key] = (score, row)

    reg = {}
    stats = []
    for key in sorted(wanted):
        if key not in best:
            stats.append(dict(target=key[0], donor=key[1], found=0))
            continue
        row = best[key][1]
        pairs = parse_aln_to_register(
            row["qaln"], row["taln"], int(row["qstart"]), int(row["tstart"]))
        reg[key] = pairs
        qlen = _f(row.get("qlen"))
        stats.append(dict(
            target=key[0], donor=key[1], found=1, aligned=len(pairs),
            alntmscore=row.get("alntmscore"), fident=row.get("fident"),
            evalue=row.get("evalue"), bits=row.get("bits"),
            qlen=row.get("qlen"), tlen=row.get("tlen"),
            coverage=(len(pairs) / qlen) if qlen else None))

    write_register(args.out, reg)
    sp = os.path.splitext(args.out)[0] + "_stats.csv"
    with open(sp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["target", "donor", "found", "aligned",
                                           "alntmscore", "fident", "evalue", "bits",
                                           "qlen", "tlen", "coverage"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(stats)

    found = [s for s in stats if s["found"]]
    print(f"\n--- registers for a given pair list ---", file=sys.stderr)
    print(f"pairs requested : {len(wanted)}", file=sys.stderr)
    print(f"pairs found     : {len(found)}", file=sys.stderr)
    if len(found) < len(wanted):
        miss = [f"{s['target']}/{s['donor']}" for s in stats if not s["found"]][:5]
        print(f"  not aligned by foldseek at all, e.g. {miss}", file=sys.stderr)
    if found:
        cov = sorted(s["coverage"] for s in found if s["coverage"])
        if cov:
            print(f"  median coverage {cov[len(cov)//2]:.3f}", file=sys.stderr)
    print(f"\nwrote {args.out}\n      {sp}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# compare
# --------------------------------------------------------------------------- #

def cmd_compare(args):
    ref = read_register(args.reference)
    test = read_register(args.test)

    rows = []
    offsets_all = Counter()

    for key in sorted(set(ref) | set(test)):
        t, d = key
        R = set(ref.get(key, []))
        T = set(test.get(key, []))
        if not R:
            rows.append(dict(target=t, donor=d, status="no_reference",
                             n_ref=0, n_test=len(T)))
            continue
        if not T:
            rows.append(dict(target=t, donor=d, status="not_retrieved",
                             n_ref=len(R), n_test=0, exact=0, recall=0.0,
                             precision=0.0))
            continue

        exact = len(R & T)

        # Where the test register sends each target residue, versus where the
        # reference does. This offset distribution is the thing that calibrates
        # register_jitter.py: if most error is +/-1, jitter at +/-1 is the right
        # ablation; if it is a broad smear, the shift nulls are the right model.
        ref_by_i = dict(R)
        off = Counter()
        for i, j in T:
            if i in ref_by_i:
                off[j - ref_by_i[i]] += 1
            else:
                off["unaligned_in_ref"] += 1
        for k, v in off.items():
            offsets_all[k] += v

        within1 = sum(v for k, v in off.items() if isinstance(k, int) and abs(k) <= 1)
        within2 = sum(v for k, v in off.items() if isinstance(k, int) and abs(k) <= 2)

        rows.append(dict(
            target=t, donor=d, status="ok",
            n_ref=len(R), n_test=len(T),
            exact=exact,
            recall=exact / len(R),
            precision=exact / len(T),
            frac_within_1=within1 / len(T),
            frac_within_2=within2 / len(T),
            frac_offset_nonzero=1 - (off.get(0, 0) / len(T)),
            donor_mismatch=int(key not in ref),
        ))

    with open(args.out, "w", newline="") as fh:
        cols = ["target", "donor", "status", "n_ref", "n_test", "exact", "recall",
                "precision", "frac_within_1", "frac_within_2",
                "frac_offset_nonzero", "donor_mismatch"]
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    ok = [r for r in rows if r["status"] == "ok"]
    print("\n--- register agreement ---", file=sys.stderr)
    print(f"pairs compared     : {len(ok)}", file=sys.stderr)
    if ok:
        for field in ["recall", "precision", "frac_within_1", "frac_within_2"]:
            vals = sorted(r[field] for r in ok)
            print(f"median {field:20s} {vals[len(vals)//2]:.3f}", file=sys.stderr)
    print("\noffset distribution (test j minus reference j):", file=sys.stderr)
    total = sum(v for v in offsets_all.values())
    for k in sorted((k for k in offsets_all if isinstance(k, int)), key=lambda x: abs(x))[:11]:
        print(f"  {k:+3d}  {offsets_all[k]:8d}  {100*offsets_all[k]/total:5.1f}%",
              file=sys.stderr)
    if "unaligned_in_ref" in offsets_all:
        print(f"  n/a  {offsets_all['unaligned_in_ref']:8d}  "
              f"{100*offsets_all['unaligned_in_ref']/total:5.1f}%  "
              "(aligned by foldseek, not by the reference)", file=sys.stderr)
    print(f"\nwrote {args.out}", file=sys.stderr)


# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", help="build a foldseek db from structures or sequences")
    e.add_argument("--structures", help="directory of PDB/CIF files (rung 1 or 2)")
    e.add_argument("--fasta", help="amino-acid fasta, with --prostt5 (rung 3)")
    e.add_argument("--prostt5", help="path to the ProstT5 foldseek weights directory")
    e.add_argument("--gpu", action="store_true")
    e.add_argument("--db", required=True)
    e.set_defaults(func=cmd_encode)

    s = sub.add_parser("search", help="search and apply the donor-admissibility filters")
    s.add_argument("--query-db", help="structure db built by `encode --structures`")
    s.add_argument("--query-fasta",
                   help="amino-acid fasta for a SEQUENCE-ONLY search; passed to "
                        "easy-search with --prostt5-model so Foldseek predicts the "
                        "3Di itself. Use instead of --query-db.")
    s.add_argument("--prostt5", help="ProstT5 weights dir, with --query-fasta")
    s.add_argument("--query-seq-fasta",
                   help="amino-acid fasta giving the sequences of a STRUCTURE query "
                        "set (--query-db). Needed for the identity filter and to "
                        "resolve foldseek's chain-suffixed names to your own ids. "
                        "Not a sequence-only search -- that is --query-fasta.")
    s.add_argument("--target-fasta",
                   help="amino-acid fasta of the TARGET/donor database, so the "
                        "identity filter works without an AF3 json layout. Dump one "
                        "with: foldseek convert2fasta <db> <db>.fasta")
    s.add_argument("--donor-depth-table",
                   help="TSV of donor_id<TAB>msa_rows, for --min-donor-depth when "
                        "the donors have no AF3 json")
    s.add_argument("--threads", type=int, default=24)
    s.add_argument("--target-db", required=True)
    s.add_argument("--out", required=True, help="TSV of accepted donors")
    s.add_argument("--tmp")
    s.add_argument("--easy", action="store_true", help="use easy-search")
    s.add_argument("--alignment-type", type=int, default=2,
                   help="Foldseek's own numbering: 0 = 3Di only, 1 = TM-align, "
                        "2 = 3Di+AA local Smith-Waterman (Foldseek's default). "
                        "TM-align (1) needs query COORDINATES and therefore cannot "
                        "be used with a sequence-only (ProstT5) query -- it dies with "
                        "'No datafile could be found for <db>_ca'. For sequence-only "
                        "work use 0 or 2.")
    s.add_argument("--evalue", type=float, default=10.0)
    s.add_argument("--max-seqs", type=int, default=1000)
    s.add_argument("--min-tm", type=float, default=0.5,
                   help="minimum alntmscore for an admissible donor")
    s.add_argument("--max-identity", type=float, default=0.2,
                   help="donor sequence identity ceiling; the paper's bound is 0.2")
    s.add_argument("--identity-mode", choices=["global", "fident", "none"], default="global",
                   help="how --max-identity is applied: 'global' re-aligns the two full "
                        "sequences (the paper's first donor); 'fident' is Foldseek's "
                        "identity over the structurally aligned residues; 'none' applies "
                        "no identity filter at all")
    s.add_argument("--min-aligned", type=int, default=30)
    s.add_argument("--min-donor-depth", type=int, default=100,
                   help="donor MSA rows; a shallow donor has nothing to lend")
    s.add_argument("--require-identity", action="store_true",
                   help="reject hits whose identity could not be computed")
    s.add_argument("--check-msa-overlap", action="store_true",
                   help="reject donors sharing MSA sequences with the target")
    s.add_argument("--max-shared", type=int, default=0)
    s.add_argument("--json-glob", default=None,
                   help="AF3 input json path template, e.g. '{id}/{id}_data.json'. "
                        "Strongly recommended: without it the identity, "
                        "disjointness and donor-depth filters are all skipped, and "
                        "foldseek's chain suffixes cannot be resolved against your "
                        "own identifiers.")
    s.set_defaults(func=cmd_search)

    pr = sub.add_parser("pairreg",
                        help="registers for a given pair list from a raw hit table")
    pr.add_argument("--raw", required=True,
                    help="the <out>.raw.tsv written by search")
    pr.add_argument("--pairs", required=True, help="TSV of target<TAB>donor")
    pr.add_argument("--out", required=True)
    pr.add_argument("--json-glob", default=None,
                    help="needed to resolve foldseek chain suffixes to your ids")
    pr.add_argument("--both-directions", action="store_true", default=True,
                    help="also take the reverse of each listed pair (default)")
    pr.add_argument("--one-direction", dest="both_directions",
                    action="store_false")
    pr.set_defaults(func=cmd_pairreg)

    c = sub.add_parser("compare", help="register agreement against a reference")
    c.add_argument("--reference", required=True, help="TM-align / SABmark register TSV")
    c.add_argument("--test", required=True, help="foldseek register TSV")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_compare)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()