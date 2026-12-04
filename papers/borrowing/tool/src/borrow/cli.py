"""Command line.

  borrow init                                  write a config template
  borrow db list | add | remove | download     the structure databases to search
  borrow search  TARGETS --db NAME             find donors, print the funnel
  borrow transplant --register R [--register2 R2]
  borrow run     TARGETS --db NAME [--db2 NAME] [--fold]

`run` is the whole method: search for a donor, optionally search a second
database for a second donor, build the AF3 inputs, and fold them if asked.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config as _config
from . import databases, fold, search, transplant


# ------------------------------------------------------------ shared flags
def add_threshold_flags(p):
    g = p.add_argument_group(
        "donor admissibility",
        "Defaults are the paper's values. A donor must be structurally close "
        "to the target and sequentially unrelated to it.")
    g.add_argument("--min-tm", type=float, help="minimum alignment TM-score (0.5)")
    g.add_argument("--max-identity", type=float,
                   help="sequence identity ceiling over aligned columns (0.2)")
    g.add_argument("--min-aligned", type=int, help="minimum register pairs (30)")
    g.add_argument("--identity", choices=["global", "fident", "none"],
                   help="identity filter for donor 1: 'global' re-aligns the full "
                        "sequences, 'fident' uses only the structurally aligned "
                        "residues, 'none' applies no identity filter (global)")
    g.add_argument("--identity2", choices=["global", "fident", "none"],
                   help="the same for donor 2. Default: fident when --db2 is the same "
                        "database as --db, as in the paper's cohort; otherwise the "
                        "same as --identity, as in its viral runs")
    g.add_argument("--min-donor-depth", type=int,
                   help="minimum rows in the donor's own alignment (100)")
    g.add_argument("--max-shared", type=int,
                   help="sequences the two alignments may share (0)")
    g.add_argument("--alignment-type", type=int,
                   help="foldseek: 2 = 3Di+AA, 0 = 3Di, 1 = TM-align (2)")
    g.add_argument("--evalue", type=float)
    g.add_argument("--max-seqs", type=int)
    g.add_argument("--threads", type=int)
    g.add_argument("--prostt5", help="directory of ProstT5 weights, for sequence queries")
    g.add_argument("--foldseek", help="foldseek executable, if not on PATH")
    g.add_argument("--register-script", help="path to foldseek_register.py")


def add_msa_flags(p):
    g = p.add_argument_group(
        "where the alignments come from",
        "The donor's own alignment is what gets transplanted, so it has to "
        "exist already. Point at AF3 data-pipeline output or at a directory of "
        "a3m files named by donor id.")
    g.add_argument("--donor-json-glob",
                   help="AF3 json template carrying unpairedMsa, with {id}")
    g.add_argument("--donor-msa-dir", help="directory of <donor>.a3m files")
    g.add_argument("--donor2-json-glob",
                   help="the same for donor 2, when its alignments live "
                        "elsewhere; defaults to donor 1's")
    g.add_argument("--donor2-msa-dir", help="the same for donor 2")
    g.add_argument("--target-json-glob",
                   help="AF3 json template for the targets, with {id}")


def resolve_db(name_or_path):
    """A registered name, or a path used directly."""
    p = Path(name_or_path).expanduser()
    if p.parent.is_dir() and any(p.parent.glob(p.name + "*")):
        return p.resolve()
    return databases.resolve(name_or_path)


# ------------------------------------------------------------ subcommands
def cmd_init(args):
    print(f"wrote {_config.write_template()}")
    print(databases.describe())
    return 0


def cmd_db(args):
    if args.db_cmd == "list":
        print(databases.describe())
    elif args.db_cmd == "add":
        print(f"{args.name} -> {databases.add(args.name, args.path)}")
    elif args.db_cmd == "remove":
        databases.remove(args.name)
        print(f"removed {args.name}")
    elif args.db_cmd == "download":
        print(f"{args.name} -> {databases.download(args.name, args.to, args.threads)}")
    return 0


def cmd_search(args):
    cfg = _config.apply_flags(_config.load(), args)
    _config.need_foldseek(cfg)
    db = resolve_db(args.db)
    out = Path(args.out)
    donors, reg = search.run_search(
        cfg, query=args.targets, target_db=db, out=out,
        query_is_structure=args.structures,
        query_seq_fasta=args.target_seq_fasta,
        target_fasta=args.donor_fasta,
        donor_depth_table=args.donor_depth_table,
        json_glob=args.target_json_glob,
        check_msa_overlap=args.check_msa_overlap,
        require_identity=args.require_identity, identity_mode=cfg["identity"])
    print(f"\ndonors  {donors}\nregister {reg}")
    return 0


def cmd_transplant(args):
    reg1 = search.read_register(args.register)
    reg2 = search.read_register(args.register2) if args.register2 else None
    stats, skipped = transplant.build(
        reg1, reg2,
        target_json_glob=args.target_json_glob, target_fasta=args.targets,
        donor_json_glob=args.donor_json_glob, donor_msa_dir=args.donor_msa_dir,
        donor2_json_glob=args.donor2_json_glob,
        donor2_msa_dir=args.donor2_msa_dir,
        out=args.out, mode=args.mode, tag=args.tag, max_rows=args.max_rows,
        seed=args.seed)
    report(stats, skipped, args.out)
    return 0 if stats else 1


def report(stats, skipped, out):
    import statistics as st
    if not stats:
        print("nothing written", file=sys.stderr)
    else:
        two = [s for s in stats if s["donor2"]]
        print(f"\n{len(stats)} transplants written to {out}"
              f"  ({len(two)} with a second donor)")
        print(f"  median target coverage, donor 1 "
              f"{st.median([s['cov1'] for s in stats]):.3f}"
              f" -> both {st.median([s['cov_union'] for s in stats]):.3f}")
        if two:
            print(f"  median coverage gained from donor 2 "
                  f"{st.median([s['cov_gain'] for s in two]):+.3f}")
            print(f"  median rows {st.median([s['rows_total'] for s in two]):.0f}"
                  f" (donor 1 alone {st.median([s['rows1'] for s in two]):.0f})")
            print(f"  median contested columns "
                  f"{st.median([s['overlap'] for s in two]):.0f}")
    for k, v in sorted(skipped.items()):
        print(f"  skipped: {k} x{v}", file=sys.stderr)


def cmd_run(args):
    cfg = _config.apply_flags(_config.load(), args)
    _config.need_foldseek(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- donor 1 ---------------------------------------------------------
    if args.register:
        reg1_path = Path(args.register)
    else:
        if not args.db:
            sys.exit("Pass --db (the database to search for donor 1), or "
                     "--register if you already have one.")
        _, reg1_path = search.run_search(
            cfg, query=args.targets, target_db=resolve_db(args.db),
            out=out / "donors_1.tsv", query_is_structure=args.structures,
            query_seq_fasta=args.target_seq_fasta,
            target_fasta=args.donor_fasta,
            donor_depth_table=args.donor_depth_table,
            json_glob=args.target_json_glob,
            check_msa_overlap=args.check_msa_overlap,
            require_identity=args.require_identity, identity_mode=cfg["identity"])
    reg1 = search.read_register(reg1_path)
    if not reg1:
        sys.exit("No target got an admissible donor. The funnel above says "
                 "which filter removed them.")

    # --- donor 2, if asked for -------------------------------------------
    reg2 = None
    if args.register2:
        reg2 = search.read_register(args.register2)
    elif args.db2:
        same = args.db and str(resolve_db(args.db2)) == str(resolve_db(args.db))
        id2 = cfg.get("identity2") or ("fident" if same else cfg["identity"])
        if same:
            # same database: donor 2 is the next admissible hit of the first search
            raw = out / "donors_1.tsv.raw.tsv"
            if not raw.is_file():
                sys.exit(f"--db2 equals --db, which takes donor 2 from the first "
                         f"search's hits, but {raw} is missing.")
            cfg["require_identity"] = args.require_identity
            reg2_path, n2 = search.second_from_same_search(
                cfg, raw, reg1,
                args.target_seq_fasta if args.structures else args.targets,
                args.donor_fasta, out / "donors_2.tsv.register.tsv",
                identity_mode=id2)
            print(f"\ndonor 2 from the same search: {n2} targets", file=sys.stderr)
        else:
            _, reg2_path = search.run_search(
                cfg, query=args.targets, target_db=resolve_db(args.db2),
                out=out / "donors_2.tsv", query_is_structure=args.structures,
                query_seq_fasta=args.target_seq_fasta,
                target_fasta=args.donor2_fasta or args.donor_fasta,
                donor_depth_table=args.donor_depth_table,
                json_glob=args.target_json_glob,
                check_msa_overlap=args.check_msa_overlap,
                require_identity=args.require_identity, identity_mode=id2)
        reg2 = search.read_register(reg2_path)
        repeat = [t for t in reg1 if t in reg2 and reg2[t][0] == reg1[t][0]]
        both = sum(1 for t in reg1 if t in reg2 and reg2[t][0] != reg1[t][0])
        print(f"\n{len(reg1)} targets with a donor in {args.db}, "
              f"{len(reg2)} in {args.db2}, {both} with a distinct donor in both")
        if repeat:
            print(f"  {len(repeat)} targets got the same donor from both "
                  f"searches and are transplanted from one donor: "
                  f"{', '.join(sorted(repeat)[:8])}"
                  f"{' ...' if len(repeat) > 8 else ''}", file=sys.stderr)

    # --- transplant ------------------------------------------------------
    stats, skipped = transplant.build(
        reg1, reg2,
        target_json_glob=args.target_json_glob, target_fasta=args.targets,
        donor_json_glob=cfg.get("donor_json_glob") or args.donor_json_glob,
        donor_msa_dir=args.donor_msa_dir,
        donor2_json_glob=args.donor2_json_glob,
        donor2_msa_dir=args.donor2_msa_dir,
        out=out / "inputs", mode=cfg["mode"], tag=args.tag,
        max_rows=args.max_rows, seed=args.seed)
    report(stats, skipped, out / "inputs")
    if not stats:
        return 1

    # --- fold, if asked for ----------------------------------------------
    if args.fold:
        af3 = cfg.get("af3_dir") or args.af3_dir
        if not af3:
            sys.exit("--fold needs --af3-dir (an AlphaFold 3 checkout) or "
                     "`af3_dir:` in the config.")
        fold.fold_all(af3, [s["input"] for s in stats], out / "predictions",
                      model_dir=args.model_dir, db_dir=args.af3_db_dir,
                      dry_run=args.dry_run)
    else:
        print(f"\nAF3 inputs are under {out / 'inputs'}. Fold them with "
              f"--fold, or submit them yourself with --norun_data_pipeline.")
    return 0


# ------------------------------------------------------------ parser
def build_parser():
    ap = argparse.ArgumentParser(
        prog="borrow", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="write a config template").set_defaults(fn=cmd_init)

    d = sub.add_parser("db", help="structure databases to search for donors")
    d.set_defaults(fn=cmd_db)
    ds = d.add_subparsers(dest="db_cmd", required=True)
    ds.add_parser("list")
    a = ds.add_parser("add", help="register a Foldseek database already on disk")
    a.add_argument("name")
    a.add_argument("path", help="the database prefix, as passed to foldseek search")
    r = ds.add_parser("remove")
    r.add_argument("name")
    dl = ds.add_parser("download", help="fetch one through `foldseek databases`")
    dl.add_argument("name", help=", ".join(sorted(databases.DOWNLOADABLE)))
    dl.add_argument("--to", required=True, help="directory to download into")
    dl.add_argument("--threads", type=int, default=8)

    def query_flags(p):
        p.add_argument("targets", help="FASTA of targets, or a Foldseek query "
                                       "database with --structures")
        p.add_argument("--structures", action="store_true",
                       help="targets is a Foldseek database of structures, so "
                            "coordinates are used instead of ProstT5")
        p.add_argument("--target-seq-fasta",
                       help="sequences of structure targets, for the identity filter")
        p.add_argument("--donor-fasta",
                       help="sequences of the donor database, for the identity "
                            "filter; without it donors whose sequence is unknown "
                            "pass unchecked")
        p.add_argument("--donor-depth-table",
                       help="TSV of donor id and alignment depth, for the "
                            "minimum-depth filter")
        p.add_argument("--check-msa-overlap", action="store_true",
                       help="reject a donor whose alignment shares sequences "
                            "with the target's")
        p.add_argument("--require-identity", action="store_true",
                       help="reject a donor whose identity could not be computed")

    s = sub.add_parser("search", help="find donors in one database")
    s.set_defaults(fn=cmd_search)
    query_flags(s)
    s.add_argument("--db", required=True, help="registered name or a path")
    s.add_argument("--out", required=True, help="accepted-donors TSV to write")
    s.add_argument("--target-json-glob")
    add_threshold_flags(s)

    t = sub.add_parser("transplant", help="build AF3 inputs from registers")
    t.set_defaults(fn=cmd_transplant)
    t.add_argument("--register", required=True)
    t.add_argument("--register2")
    t.add_argument("--targets", help="FASTA of target sequences")
    t.add_argument("--out", required=True)
    t.add_argument("--mode", choices=["stack", "partition"], default="stack")
    t.add_argument("--tag")
    t.add_argument("--max-rows", type=int, default=0,
                   help="cap rows per transplant (0 = no cap)")
    t.add_argument("--seed", type=int, default=1)
    add_msa_flags(t)

    n = sub.add_parser("run", help="search, transplant, and optionally fold")
    n.set_defaults(fn=cmd_run)
    query_flags(n)
    n.add_argument("--db", help="database to search for donor 1")
    n.add_argument("--db2", help="database to search for donor 2; omit for one donor")
    n.add_argument("--donor2-fasta", help="sequences of the second donor database")
    n.add_argument("--register", help="skip the first search, use this register")
    n.add_argument("--register2", help="skip the second search, use this register")
    n.add_argument("--out", required=True)
    n.add_argument("--mode", choices=["stack", "partition"],
                   help="how two donors share a contested column (stack)")
    n.add_argument("--tag")
    n.add_argument("--max-rows", type=int, default=0)
    n.add_argument("--seed", type=int, default=1)
    n.add_argument("--fold", action="store_true", help="run AlphaFold 3 on the inputs")
    n.add_argument("--af3-dir", help="AlphaFold 3 checkout")
    n.add_argument("--model-dir", help="AF3 model parameters")
    n.add_argument("--af3-db-dir", help="AF3 databases (unused: the pipeline is skipped)")
    n.add_argument("--dry-run", action="store_true", help="print the fold commands only")
    add_msa_flags(n)
    add_threshold_flags(n)

    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
