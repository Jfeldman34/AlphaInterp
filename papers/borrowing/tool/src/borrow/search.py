"""Find a donor: search the target against a structure database.

This does not reimplement the retrieval. It calls `foldseek_register.py search`,
the script the paper ran, with the paper's parameters, and reads back the two
files it writes:

    <out>.tsv                one accepted donor per target, with its scores
    <out>.tsv.register.tsv   the residue correspondences, columns target donor i j

The search itself is Foldseek. Starting from a sequence, ProstT5 predicts the
3Di string first, so no structure of the target is needed; starting from a
structure, pass a Foldseek query database instead and the coordinates are used
directly.

Retrieval is then filtered down to admissible donors: structurally similar
(TM >= min_tm over enough residues) but sequentially unrelated (identity below
max_identity, no shared alignment rows), and deep enough to have something to
lend. The funnel is printed, including the rejections, because conditioning on
"a good donor was found" would flatter every number downstream.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def register_script(cfg: dict) -> Path:
    """Locate foldseek_register.py: config, then env, then inside the package."""
    for cand in (cfg.get("register_script"),
                 os.environ.get("BORROW_REGISTER_SCRIPT"),
                 Path(__file__).with_name("scripts") / "foldseek_register.py"):
        if cand and Path(cand).is_file():
            return Path(cand)
    sys.exit("Cannot find foldseek_register.py, which performs the search and\n"
             "builds the register. It ships in borrow/scripts/; if this is a\n"
             "source checkout, point at it with --register-script or\n"
             "`register_script:` in the config.")


def run_search(cfg, *, query, target_db, out, query_is_structure=False,
               query_seq_fasta=None, target_fasta=None, donor_depth_table=None,
               json_glob=None, check_msa_overlap=False, tmp=None,
               require_identity=False, identity_mode="global", extra=()):
    """One search. `out` is the accepted-donors TSV; the register lands beside it."""
    script = register_script(cfg)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(script), "search",
           "--target-db", str(target_db),
           "--out", str(out),
           "--min-tm", str(cfg["min_tm"]),
           "--max-identity", str(cfg["max_identity"]),
           "--min-aligned", str(cfg["min_aligned"]),
           "--min-donor-depth", str(cfg["min_donor_depth"]),
           "--max-shared", str(cfg["max_shared"]),
           "--alignment-type", str(cfg["alignment_type"]),
           "--evalue", str(cfg["evalue"]),
           "--max-seqs", str(cfg["max_seqs"]),
           "--threads", str(cfg["threads"]),
           "--identity-mode", identity_mode]

    if query_is_structure:
        cmd += ["--query-db", str(query)]
        if query_seq_fasta:
            cmd += ["--query-seq-fasta", str(query_seq_fasta)]
    else:
        from . import config as _config
        cmd += ["--query-fasta", str(query), "--prostt5", _config.need_prostt5(cfg)]

    if target_fasta:
        cmd += ["--target-fasta", str(target_fasta)]
    if donor_depth_table:
        cmd += ["--donor-depth-table", str(donor_depth_table)]
    if json_glob:
        cmd += ["--json-glob", str(json_glob)]
    if check_msa_overlap:
        cmd += ["--check-msa-overlap"]
    if require_identity:
        cmd += ["--require-identity"]
    if tmp:
        cmd += ["--tmp", str(tmp)]
    cmd += list(extra)

    print("+ " + " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)

    reg = out.with_name(out.name + ".register.tsv")
    if not reg.is_file():
        sys.exit(f"The search finished but wrote no register at {reg}.")
    return out, reg


def read_donors(path):
    """The accepted-donor table, keyed by target."""
    rows = {}
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows[r["target"].strip()] = r
    return rows


def read_register(path):
    """{target: (donor, [(i, j), ...])}, one donor per target, 0-based.

    Same reader the two-donor transplant uses, so both sides agree on which
    donor a register file is about.
    """
    pairs, donor_of = defaultdict(list), {}
    with open(path) as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        need = {"target", "donor", "i", "j"}
        if not need <= set(rdr.fieldnames or []):
            sys.exit(f"{path}: expected columns {sorted(need)}, got {rdr.fieldnames}")
        for r in rdr:
            t, d = r["target"].strip(), r["donor"].strip()
            if t in donor_of and donor_of[t] != d:
                continue                       # first donor seen wins
            donor_of[t] = d
            pairs[t].append((int(r["i"]), int(r["j"])))
    return {t: (donor_of[t], sorted(set(v))) for t, v in pairs.items()}


def exclude_donors(src_register, used, dest):
    """Write `src_register` without any (target, donor) already used.

    This is how the second donor is kept distinct from the first when both
    searches hit the same database.
    """
    kept = 0
    with open(src_register) as fh, open(dest, "w", newline="") as out:
        rdr = csv.DictReader(fh, delimiter="\t")
        w = csv.DictWriter(out, fieldnames=rdr.fieldnames, delimiter="\t")
        w.writeheader()
        for r in rdr:
            if used.get(r["target"].strip()) == r["donor"].strip():
                continue
            w.writerow(r)
            kept += 1
    return dest, kept


def second_from_same_search(cfg, raw_path, reg1, query_fasta, donor_fasta, out_register,
                            identity_mode="fident"):
    """Donor 2 from the SAME search as donor 1: the next hit in Foldseek's ranking,
    other than the target and donor 1, that passes the same filters (aligned
    residues, identity). This is the paper's two-donor procedure.

    identity_mode 'none' applies no identity filter: donor 2 is simply the
    highest-ranked other hit with enough aligned residues.
    identity_mode 'fident' (the paper's cohort) screens on Foldseek's identity over
    the structurally aligned residues. 'global' uses foldseek_register.percent_identity,
    the function that screened donor 1; without donor sequences it cannot be
    computed, and such a hit is skipped under require_identity and accepted
    unchecked otherwise, as in the search.
    """
    import importlib.util
    import re
    spec = importlib.util.spec_from_file_location("fr", register_script(cfg))
    fr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fr)

    def base(n):
        return re.sub(r"\.(cif|pdb|mmcif|ent)(\.gz)?$", "", n.split()[0])

    qseq = {base(k): v for k, v in fr.read_fasta(query_fasta).items()} if query_fasta else {}
    dseq = {base(k): v for k, v in fr.read_fasta(donor_fasta).items()} if donor_fasta else {}
    require = cfg.get("require_identity", False)
    picked = {}
    with open(raw_path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            q, t = base(r["query"]), base(r["target"])
            if q in picked or q not in reg1 or t == q or t == reg1[q][0]:
                continue
            pairs = fr.parse_aln_to_register(r["qaln"], r["taln"],
                                             int(r["qstart"]), int(r["tstart"]))
            if len(pairs) < cfg["min_aligned"]:
                continue
            if identity_mode == "none":
                pass
            elif identity_mode == "fident":
                if float(r["fident"]) > cfg["max_identity"]:
                    continue
            elif q in qseq and t in dseq:
                if fr.percent_identity(qseq[q], dseq[t]) > cfg["max_identity"]:
                    continue
            elif require:
                continue
            picked[q] = (t, pairs)
    fr.write_register(out_register, {(q, t): p for q, (t, p) in picked.items()})
    return out_register, len(picked)
