"""Write the donor's alignment onto the target's columns.

One donor (SI Algorithm 1): every row of the donor's alignment becomes a row of
the target's, with each donor residue placed at the target column the register
pairs it to. Columns outside the register are gaps. The target's own sequence is
row 1, there is no paired alignment, and templates are off, so the structural
information arrives only through the alignment.

Two donors: each donor's rows are built that way against its own register and
the two sets are concatenated. The two modes differ only in columns both
registers claim:

  stack      both donors write the contested column. Each donor's view of its
             own region stays intact, but the model sees two unrelated
             proteins' evidence for one position.
  partition  the first donor owns every contested column; the second
             contributes only where the first is silent.

Donor rows come from the donor's own alignment, either an AF3 json carrying
unpairedMsa or a plain a3m. Lowercase insertion columns are dropped so each row
indexes by donor residue.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path


# ------------------------------------------------------------------ reading
def protein_of(path):
    for s in json.load(open(path)).get("sequences", []):
        if s.get("protein"):
            return s["protein"]
    return None


def find_json(template, name):
    """Try the name as given, then lowercased, then uppercased."""
    for n in (name, name.lower(), name.upper()):
        hits = glob.glob(template.format(id=n))
        if hits:
            return hits[0]
    return None


def a3m_rows(msa):
    """a3m text -> list of query-length strings, insertion columns dropped."""
    if not msa:
        return []
    seqs, cur = [], []
    for line in msa.splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
        elif line:
            cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    return ["".join(c for c in s if not c.islower() and c != ".") for s in seqs]


def donor_rows(name, *, json_glob=None, msa_dir=None):
    """The donor's alignment rows, minus its own query row.

    Looks for an AF3 json with unpairedMsa first, then <msa_dir>/<name>.a3m.
    """
    if json_glob:
        p = find_json(json_glob, name)
        if p:
            prot = protein_of(p) or {}
            rows = a3m_rows(prot.get("unpairedMsa"))
            if rows:
                return rows[1:]
    if msa_dir:
        for n in (name, name.lower(), name.upper()):
            for ext in (".a3m", ".a3m.gz"):
                p = Path(msa_dir) / (n + ext)
                if p.is_file():
                    if p.suffix == ".gz":
                        import gzip
                        text = gzip.open(p, "rt").read()
                    else:
                        text = p.read_text()
                    rows = a3m_rows(text)
                    if rows:
                        return rows[1:]
    return []


def target_sequence(name, *, json_glob=None, fasta=None):
    if json_glob:
        p = find_json(json_glob, name)
        if p:
            prot = protein_of(p)
            if prot:
                return prot["sequence"]
    if fasta:
        for k, v in read_fasta(fasta).items():
            if k == name or k.lower() == name.lower():
                return v
    return None


def read_fasta(path):
    out, name, cur = {}, None, []
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            if name is not None:
                out[name] = "".join(cur)
            name, cur = line[1:].split()[0], []
        elif line:
            cur.append(line)
    if name is not None:
        out[name] = "".join(cur)
    return out


# ------------------------------------------------------------------ building
def transplant_rows(L, reg, rows):
    """One donor's rows mapped onto a length-L target, gapped elsewhere."""
    out = []
    for row in rows:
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


def af3_record(name, sequence, body_rows, seed=1):
    """An AF3 input whose only evidence is the transplanted rows."""
    msa = f">query\n{sequence}\n" + "".join(
        f">donor_{k}\n{r}\n" for k, r in enumerate(body_rows))
    return {"name": name, "modelSeeds": [seed], "dialect": "alphafold3",
            "version": 2,
            "sequences": [{"protein": {"id": "A", "sequence": sequence,
                                       "unpairedMsa": msa, "pairedMsa": "",
                                       "templates": []}}]}


def build(reg1, reg2=None, *, target_json_glob=None, target_fasta=None,
          donor_json_glob=None, donor_msa_dir=None,
          donor2_json_glob=None, donor2_msa_dir=None,
          out, mode="stack", tag=None, max_rows=0, seed=1):
    """Write one AF3 input per target. Returns the stats rows.

    reg1/reg2 are {target: (donor, pairs)} as read from a register TSV.

    Two donors drawn from two databases usually have their alignments in two
    different places, so donor 2 has its own glob and directory; when those are
    not given it falls back to donor 1's.
    """
    if donor2_json_glob is None and donor2_msa_dir is None:
        donor2_json_glob, donor2_msa_dir = donor_json_glob, donor_msa_dir
    tag = tag or mode
    reg2 = reg2 or {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats, skipped = [], Counter()

    for t in sorted(reg1):
        d1, r1 = reg1[t]
        seq = target_sequence(t, json_glob=target_json_glob, fasta=target_fasta)
        if seq is None:
            skipped["no target sequence"] += 1
            continue
        L = len(seq)

        # An empty donor 1 is not fatal: donor 2 may still have something to
        # contribute, and the only real failure is a transplant with no rows at
        # all, which is caught below.
        rows1 = donor_rows(d1, json_glob=donor_json_glob, msa_dir=donor_msa_dir)
        if not rows1:
            skipped["donor 1 contributed no rows"] += 1

        d2, r2, rows2 = "", [], []
        if t in reg2 and reg2[t][0] != d1:
            cand, cand_pairs = reg2[t]
            cand_rows = donor_rows(cand, json_glob=donor2_json_glob,
                                   msa_dir=donor2_msa_dir)
            if cand_rows:
                d2, r2, rows2 = cand, cand_pairs, cand_rows
            else:
                skipped["no donor 2 alignment"] += 1
        elif reg2:
            skipped["no second donor"] += 1

        cov1 = {i for i, _ in r1}
        r2_eff = ([p for p in r2 if p[0] not in cov1]
                  if mode == "partition" else list(r2))
        cov2 = {i for i, _ in r2_eff}

        body = transplant_rows(L, r1, rows1)
        if r2_eff:
            body += transplant_rows(L, r2_eff, rows2)
        if max_rows and len(body) > max_rows:
            body = body[:max_rows]
        if not body:
            skipped["empty transplant"] += 1
            continue

        name = f"{t}__{d1}" + (f"+{d2}" if d2 else "") + f"__{tag}"
        safe = name.replace("/", "_")
        d = out / safe
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{safe}_data.json").write_text(
            json.dumps(af3_record(safe, seq, body, seed=seed)))

        stats.append(dict(target=t, donor1=d1, donor2=d2, length=L,
                          pairs1=len(r1), pairs2=len(r2_eff), pairs2_raw=len(r2),
                          rows1=len(rows1), rows2=len(rows2),
                          rows_total=len(body),
                          cov1=round(len(cov1) / L, 4),
                          cov_union=round(len(cov1 | cov2) / L, 4),
                          cov_gain=round(len(cov2 - cov1) / L, 4),
                          overlap=len({i for i, _ in r2} & cov1),
                          input=str(d / f"{safe}_data.json")))

    if stats:
        sp = out / f"transplant_stats_{tag}.csv"
        with open(sp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
    return stats, skipped
