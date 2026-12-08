#!/usr/bin/env python3
"""Accession tables for release: every target and every donor actually used.

Writes to ./release_ids/ :

  targets_<cohort>.csv        one row per target used in the paper
  donors_<cohort>.csv         one row per distinct target-donor pair
  matched_natural_pairs.csv   designed <-> natural structural partners
  MANIFEST.txt                inputs used, rows dropped, and any disagreements

Donor roles emitted:
  swissprot_d1   first donor, Swiss-Prot (AFDB), fident criterion
  swissprot_d2   second donor, same search, fident criterion
  bfvd_d1        first donor, BFVD, fident criterion  (viral only)
  designed_d1    designed cohort, Swiss-Prot, GLOBAL criterion (stated in the paper)

Run from $MT:
    cd /storage/project/r-jskolnick3-0/jfeldman34/msa_transplant
    python3 -I make_accession_tables.py
"""
import csv, glob, json, os, re, collections

OUT = "release_ids"
os.makedirs(OUT, exist_ok=True)
MAN = []
def note(s):
    MAN.append(s); print(s)

def rd(p, delim=","):
    with open(p) as fh:
        return list(csv.DictReader(fh, delimiter=delim))

# ---- accession parsing --------------------------------------------------
AFDB = re.compile(r"^AF-(.+?)-F\d+-model_v\d+$")
def parse_donor(d):
    if not d:
        return "", ""
    m = AFDB.match(d)
    if m:
        return "AFDB", m.group(1)          # keeps isoforms such as Q8BYR5-6
    return "BFVD", d                       # BFVD ids are bare UniProt accessions

def split_target(t):
    if "_" in t:
        a, b = t.rsplit("_", 1)
        if len(b) <= 3:
            return a, b
    return t, ""

# ---- loaders ------------------------------------------------------------
def tm_map(p, key="tm_exp"):
    d = {}
    if not p or not os.path.exists(p):
        note(f"  MISSING  {p}"); return d
    for r in rd(p):
        tid = (r.get("id") or r.get("target") or "").split("__")[0].upper()
        try: d[tid] = float(r[key])
        except (KeyError, TypeError, ValueError): pass
    note(f"  ok       {p}  ({len(d)} rows)")
    return d

def register(p):
    don, n = {}, collections.Counter()
    if not os.path.exists(p):
        note(f"  MISSING  {p}"); return don, n
    with open(p) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            t = r["target"].upper()
            don.setdefault(t, r.get("donor"))
            n[t] += 1
    note(f"  ok       {p}  ({len(don)} targets)")
    return don, n

def raw_tables(d):
    out = {}
    for p in sorted(set(glob.glob(os.path.join(d, "*raw*.tsv"))
                        + glob.glob(os.path.join(d, "**", "*raw*.tsv"), recursive=True))):
        try: rows = rd(p, "\t")
        except Exception as e:
            note(f"  unreadable {p}: {e}"); continue
        if not rows or "query" not in rows[0]:
            continue
        out[p] = {(r["query"].upper(), r.get("target")): r for r in rows}
    return out

def hit_fields(tables, tgt, donor):
    for p, idx in tables.items():
        r = idx.get((tgt.upper(), donor))
        if r:
            return (r.get("fident", ""), r.get("alnlen", ""),
                    r.get("evalue", ""), os.path.basename(p))
    return "", "", "", ""

def _rows_from_json(o, jpath):
    """Rows in a donor's unpaired MSA, however AF3 stored it."""
    try:
        prot = o["sequences"][0]["protein"]
    except (KeyError, IndexError, TypeError):
        return None, ""
    m = prot.get("unpairedMsa")
    if isinstance(m, str) and m.strip():
        return m.count(">"), "unpairedMsa"
    mp = prot.get("unpairedMsaPath")
    for cand in ([mp] if mp else []) + sorted(
            glob.glob(os.path.join(os.path.dirname(jpath), "*.a3m"))):
        if cand and os.path.exists(cand):
            try:
                n = sum(1 for l in open(cand, errors="replace") if l.startswith(">"))
                if n: return n, os.path.basename(cand)
            except Exception:
                pass
    return None, ""

def donor_depths(root, wanted):
    """donor id -> rows in its unpaired MSA. Only opens files whose name matches
    a donor we care about, so this stays cheap on a tree full of target inputs."""
    d, how = {}, collections.Counter()
    for p in glob.iglob(os.path.join(root, "**", "*_data.json"), recursive=True):
        stem = os.path.basename(p)[:-len("_data.json")]
        for cand in (stem, stem.upper(), stem.replace("_", "-")):
            if cand in wanted and cand not in d:
                try:
                    o = json.load(open(p))
                except Exception:
                    break
                n, src = _rows_from_json(o, p)
                if n:
                    d[o.get("name", cand)] = n; how[src] += 1
                break
    if how:
        note(f"  donor MSA rows read from: {dict(how)}")
    return d

# ---- cohort definitions -------------------------------------------------
COHORTS = [
    dict(name="cohort", dir="cohort",
         scores={"nomsa": "cohort/scores_nomsa.csv",
                 "own": "cohort/scores_ownmsa.csv",
                 "transplant_d1": "cohort/fident2/scores_fident_d1.csv",
                 "template_d1": "cohort/fident2/scores_tpl_d1.csv",
                 "stacked_d2": "cohort/fident2/scores_fident_both.csv"},
         regs=[("swissprot_d1", "cohort/fident2/fident_d1.register.tsv", "fident"),
               ("swissprot_d2", "cohort/fident2/fident_d2.register.tsv", "fident")],
         dtm="cohort/fident2/donor_fold_verification_fident.csv",
         axes="cohort/orphan_axes.csv",
         keep_without_donor=False),
    dict(name="viral", dir="viral_proteins",
         scores={"nomsa": "viral_proteins/scores_nomsa37.csv",
                 "own": "viral_proteins/scores_ownmsa37.csv",
                 "transplant_d1": "viral_proteins/fident2/scores_fident_d1.csv",
                 "template_d1": "viral_proteins/fident2/scores_tpl_d1.csv",
                 "bfvd_d1": "viral_proteins/fident2/scores_bfvd_fident_d1.csv",
                 "stacked_d2": "viral_proteins/fident2/scores_fident_both.csv"},
         regs=[("swissprot_d1", "viral_proteins/fident2/fident_d1.register.tsv", "fident"),
               ("swissprot_d2", "viral_proteins/fident2/fident_d2.register.tsv", "fident"),
               ("bfvd_d1", "viral_proteins/fident2/bfvd_fident_d1.register.tsv", "fident")],
         dtm="viral_proteins/fident2/donor_fold_verification_fident.csv",
         axes=None,
         keep_without_donor=True),
    dict(name="designed", dir="designed_proteins",
         scores={"nomsa": "designed_proteins/scores_nomsa94.csv",
                 "own": "designed_proteins/scores_ownmsa94.csv",
                 "transplant_d1": "designed_proteins/scores_transplant94.csv"},
         regs=[("designed_d1", "designed_proteins/donors_designed94.tsv.register.tsv",
                "global")],
         dtm="designed_proteins/donor_fold_verification.csv",
         axes=None,
         keep_without_donor=True),   # the all-94 no-MSA median is a reported result
]

# Donors excluded by hand. These two viral second donors were folded but contributed
# nothing -- 7ZU3's donor had no alignment file and 9XPC's returned a query-only
# alignment -- so the paper's second-donor test runs on 35 of the 37, not 37.
EXCLUDE = {("viral", "swissprot_d2"): {"7ZU3", "9XPC"}}

# the designed cohort has a second register written at build time; cross-check it
CROSSCHECK = ("designed", "designed_proteins/features_transplant94/register_gapped_full.tsv")

for C in COHORTS:
    name = C["name"]
    note(f"\n=== {name} ===")
    if not os.path.isdir(C["dir"]):
        note(f"  SKIP: no directory {C['dir']}"); continue

    sc = {k: tm_map(v) for k, v in C["scores"].items()}
    dtm = tm_map(C["dtm"], key="tm_target_vs_donor") if C["dtm"] else {}
    tables = raw_tables(C["dir"])
    note(f"  raw hit tables: {[os.path.basename(p) for p in tables] or 'none'}")

    AX = {}
    if C["axes"] and os.path.exists(C["axes"]):
        AX = {r["id"].upper(): r for r in rd(C["axes"]) if r.get("id")}
        note(f"  ok       {C['axes']}  ({len(AX)} rows)")

    reg_data = {role: (register(p) + (crit,)) for role, p, crit in C["regs"]}

    if name == CROSSCHECK[0] and os.path.exists(CROSSCHECK[1]):
        alt, _ = register(CROSSCHECK[1])
        prim = reg_data["designed_d1"][0]
        diff = [t for t in alt if t in prim and alt[t] != prim[t]]
        note(f"  cross-check against {os.path.basename(CROSSCHECK[1])}: "
             f"{len(alt)} targets, {len(diff)} donor disagreements"
             + (f" -> {diff[:5]}" if diff else " (identical; not emitted twice)"))

    with_donor = {t for role in reg_data for t in reg_data[role][0]}
    scored = set(sc.get("nomsa", {})) | set(sc.get("own", {}))
    targets = sorted(scored | with_donor) if C["keep_without_donor"] \
        else sorted(with_donor)
    dropped = sorted((scored | with_donor) - set(targets))
    if dropped:
        note(f"  dropped {len(dropped)} target(s) with no donor: {dropped}")

    wanted = {d for role in reg_data for d in reg_data[role][0].values() if d}
    depths = donor_depths(C["dir"], wanted)
    note(f"  donor MSA depths found for {len(depths)} of {len(wanted)} donors")

    # ---- targets --------------------------------------------------------
    tp = os.path.join(OUT, f"targets_{name}.csv")
    cols = ["target_id", "pdb_id", "chain", "has_donor", "own_msa_rows", "n_uniref90",
            "lowest_rank_90pct", "tm_no_msa", "tm_own_msa",
            "tm_transplant_d1", "tm_template_d1", "tm_bfvd_d1"]
    with open(tp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for t in targets:
            pdb, ch = split_target(t); a = AX.get(t, {})
            w.writerow({
                "target_id": t, "pdb_id": pdb, "chain": ch,
                "has_donor": int(t in with_donor),
                "own_msa_rows": a.get("rows", ""),
                "n_uniref90": a.get("n_uniref", ""),
                "lowest_rank_90pct": a.get("span90_rank", ""),
                "tm_no_msa": sc.get("nomsa", {}).get(t, ""),
                "tm_own_msa": sc.get("own", {}).get(t, ""),
                "tm_transplant_d1": sc.get("transplant_d1", {}).get(t, ""),
                "tm_template_d1": sc.get("template_d1", {}).get(t, ""),
                "tm_bfvd_d1": sc.get("bfvd_d1", {}).get(t, ""),
            })
    note(f"  wrote    {tp}  ({len(targets)} targets)")

    # ---- donors ---------------------------------------------------------
    dp = os.path.join(OUT, f"donors_{name}.csv")
    FOLDED = {"swissprot_d1": "transplant_d1", "designed_d1": "transplant_d1",
              "swissprot_d2": "stacked_d2", "bfvd_d1": "bfvd_d1"}
    cols = ["target_id", "pdb_id", "chain", "role", "selection_criterion",
            "donor_database", "donor_id", "uniprot_accession", "fident", "aln_len",
            "evalue", "register_pairs", "register_coverage", "donor_msa_rows",
            "target_donor_tm", "hit_table"]
    n = 0
    with open(dp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for role, (don, npair, crit) in reg_data.items():
            folded_in = sc.get(FOLDED.get(role, ""), {})
            base = sc.get("transplant_d1", {})

            dropped_by_hand = EXCLUDE.get((name, role), set())

            def used(t):
                """A prediction was run with this donor, and it contributed."""
                return t in folded_in and t.split("_")[0] not in dropped_by_hand

            skip = [t for t in sorted(don) if not used(t)]
            if skip:
                note(f"    {role}: dropped {len(skip)} donor(s) never used: {skip}")
            for t in sorted(don):
                if not used(t):
                    continue
                d = don[t]
                db, acc = parse_donor(d)
                fid, aln, ev, src = hit_fields(tables, t, d)
                pdb, ch = split_target(t)
                a = AX.get(t, {})
                try: ln = float(a["L"]) if a.get("L") else None
                except (KeyError, ValueError): ln = None
                w.writerow({
                    "target_id": t, "pdb_id": pdb, "chain": ch, "role": role,
                    "selection_criterion": crit,
                    "donor_database": "BFVD" if role.startswith("bfvd") else db,
                    "donor_id": d, "uniprot_accession": acc,
                    "fident": fid, "aln_len": aln, "evalue": ev,
                    "register_pairs": npair[t],
                    "register_coverage": f"{npair[t]/ln:.4f}" if ln else "",
                    "donor_msa_rows": depths.get(d, ""),
                    "target_donor_tm": dtm.get(t, "") if role.endswith("_d1") else "",
                    "hit_table": src,
                })
                n += 1
    note(f"  wrote    {dp}  ({n} target-donor pairs)")
    for role in reg_data:
        tot = len(reg_data[role][0])
        note(f"    {role:14} selected {tot:4}")
    uniq = len({(r, d) for r, (dd, _, _) in reg_data.items() for d in dd.values()})
    note(f"  distinct donors across roles: "
         f"{len({d for _, (dd, _, _) in reg_data.items() for d in dd.values()})}")

# ---- matched natural partners -------------------------------------------
note("\n=== matched natural pairs ===")
src = "designed_proteins/matched_natural_pairs.csv"
if os.path.exists(src):
    rows = rd(src)
    note(f"  ok       {src}  ({len(rows)} rows); columns {list(rows[0].keys())}")
    outp = os.path.join(OUT, "matched_natural_pairs.csv")
    extra = [c for c in rows[0] if c not in ("designed", "natural")]
    with open(outp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["designed_id", "designed_pdb_id", "natural_id",
                    "natural_pdb_id"] + extra)
        for r in rows:
            d, nn = r.get("designed", ""), r.get("natural", "")
            w.writerow([d, split_target(d)[0], nn, split_target(nn)[0]]
                       + [r.get(c, "") for c in extra])
    note(f"  wrote    {outp}")
else:
    note(f"  MISSING  {src}")

with open(os.path.join(OUT, "MANIFEST.txt"), "w") as fh:
    fh.write("Inputs used to build the accession tables.\n"
             "Generated by make_accession_tables.py\n\n")
    fh.write("\n".join(MAN) + "\n")
print(f"\nmanifest -> {OUT}/MANIFEST.txt")