#!/usr/bin/env python3
"""
gen_features.py -- run AF3's data pipeline (MSA generation, no inference) over a
directory of input JSONs, with flock claiming so many array tasks share the work.

Same pattern as the earlier monomer feature generation, with three differences:
  * reads a DIRECTORY of <name>/<name>_data.json rather than one list-of-objects file
  * skips a protein when its output json already exists, so a requeued job resumes
  * takes the HMMER binaries explicitly when given, instead of relying on PATH

Requires `module load hmmer` in the sbatch (or --hmmer-bin). Without it AF3's
binary paths resolve to None and the pipeline dies in check_binary_exists.

Templates: the input JSONs carry "templates": [], so the pipeline skips the
template search. This script verifies that on the way out and complains loudly if
any output comes back with templates attached.
"""

import argparse
import fcntl
import glob
import json
import os
import random
import subprocess
import sys
import time

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)


def _config():
    """configs/alphafold.yaml, shared with run_af3_on_features.py."""
    path = os.environ.get("AF3_CONFIG",
                          os.path.join(_REPO, "configs", "alphafold.yaml"))
    if not os.path.isfile(path):
        return {}, path
    with open(path) as fh:
        return (yaml.safe_load(fh) or {}), path


def claim(processing_file, name):
    """Atomically claim a protein. Returns False if another task already has it."""
    with open(processing_file, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            if name in fh.read().splitlines():
                return False
            fh.write(name + "\n")
            fh.flush()
            return True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def release(processing_file, name):
    try:
        with open(processing_file, "r+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                rows = fh.read().splitlines()
                fh.seek(0)
                fh.truncate()
                for r in rows:
                    if r != name:
                        fh.write(r + "\n")
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    except FileNotFoundError:
        pass


def done(out_dir, name):
    """AF3 may lowercase the directory name, so check both."""
    for n in (name, name.lower()):
        p = os.path.join(out_dir, n, f"{n}_data.json")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True,
                    help="directory of <name>/<name>_data.json inputs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--af3-dir", default=None,
                    help="directory holding run_alphafold.py; defaults to the "
                         "bundled copy in third_party/alphafold3")
    ap.add_argument("--db-dir", default=None,
                    help="defaults to db_dir in configs/alphafold.yaml")
    ap.add_argument("--model-dir", default=None,
                    help="defaults to model_dir in configs/alphafold.yaml")
    ap.add_argument("--hmmer-bin", default=None,
                    help="directory holding jackhmmer etc. Omit if they are on PATH "
                         "via `module load hmmer`.")
    ap.add_argument("--processing-file", default=None,
                    help="defaults to <out-dir>/feature_processing_file.txt")
    ap.add_argument("--limit", type=int, default=0, help="stop after N proteins")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=1,
                    help="model seed written into each output JSON (default 1)")
    ap.add_argument("--random-seed", action="store_true",
                    help="draw a random seed per protein instead of --seed")
    args = ap.parse_args()

    cfg, cfg_path = _config()
    af3_dir   = args.af3_dir   or cfg.get("af3_dir") or os.path.join(
        _REPO, "third_party", "alphafold3")
    db_dir    = args.db_dir    or cfg.get("db_dir")
    model_dir = args.model_dir or cfg.get("model_dir")
    hmmer_bin = args.hmmer_bin or cfg.get("hmmer_bin")
    for name, value in (("db_dir", db_dir), ("model_dir", model_dir)):
        if not value:
            sys.exit(f"{name} is not set: add it to {cfg_path} or pass "
                     f"--{name.replace(chr(95), chr(45))}.")

    os.makedirs(args.out_dir, exist_ok=True)
    pf = args.processing_file or os.path.join(args.out_dir,
                                              "feature_processing_file.txt")
    if not os.path.exists(pf):
        open(pf, "w").close()

    inputs = sorted(glob.glob(os.path.join(args.in_dir, "*", "*_data.json")))
    print(f"{len(inputs)} inputs in {args.in_dir}", file=sys.stderr)

    n_done = n_skip = n_ok = n_fail = 0
    failures = []

    for path in inputs:
        name = os.path.basename(os.path.dirname(path))

        if done(args.out_dir, name):
            n_done += 1
            continue
        if not claim(pf, name):
            n_skip += 1
            continue

        cmd = [sys.executable, os.path.join(af3_dir, "run_alphafold.py"),
               f"--json_path={path}",
               f"--output_dir={args.out_dir}",
               f"--db_dir={db_dir}",
               f"--model_dir={model_dir}",
               "--run_data_pipeline", "--norun_inference"]
        if hmmer_bin:
            for tool in ("jackhmmer", "nhmmer", "hmmalign", "hmmsearch", "hmmbuild"):
                cmd.append(f"--{tool}_binary_path={os.path.join(hmmer_bin, tool)}")

        print(f"=== {name} ===", file=sys.stderr)
        if args.dry_run:
            print("  " + " ".join(cmd), file=sys.stderr)
            release(pf, name)
            continue

        t0 = time.time()
        try:
            subprocess.run(cmd, check=True)
            out = done(args.out_dir, name)
            if not out:
                raise RuntimeError("pipeline returned 0 but wrote no output json")

            # Write the model seed, then verify what came back.
            seed = random.randrange(1, 2**31) if args.random_seed else args.seed
            with open(out) as fh:
                doc = json.load(fh)
            doc["modelSeeds"] = [seed]
            with open(out, "w") as fh:
                json.dump(doc, fh)
            prot = doc["sequences"][0]["protein"]
            rows = sum(1 for l in (prot.get("unpairedMsa") or "").splitlines()
                       if l.startswith(">"))
            tmpl = len(prot.get("templates") or [])
            paired = sum(1 for l in (prot.get("pairedMsa") or "").splitlines()
                         if l.startswith(">"))
            print(f"  ok in {time.time()-t0:.0f}s, seed {seed}, {rows} unpaired "
                  f"MSA rows, {paired} paired, {tmpl} templates", file=sys.stderr)
            if paired > 1:
                print(f"  WARNING {name}: pairedMsa holds {paired} rows. These are "
                      f"monomers; every analysis here uses the unpaired alignment "
                      f"alone, so the paired alignment should contain the query or "
                      f"nothing.", file=sys.stderr)
            if tmpl:
                print(f"  WARNING {name}: {tmpl} TEMPLATES present -- the input's "
                      f"empty templates list did not suppress the search. Strip them "
                      f"before folding.", file=sys.stderr)
            if rows == 0:
                print(f"  WARNING {name}: empty MSA", file=sys.stderr)
            n_ok += 1
        except Exception as e:
            print(f"  FAILED {name}: {e}", file=sys.stderr)
            failures.append(name)
            n_fail += 1
        finally:
            release(pf, name)

        if args.limit and n_ok >= args.limit:
            break

    print(f"\nalready done {n_done}, claimed elsewhere {n_skip}, "
          f"generated {n_ok}, failed {n_fail}", file=sys.stderr)
    if failures:
        fp = os.path.join(args.out_dir,
                          f"failures_{os.environ.get('SLURM_ARRAY_TASK_ID','0')}.txt")
        with open(fp, "w") as fh:
            fh.write("\n".join(failures) + "\n")
        print(f"  failures listed in {fp}", file=sys.stderr)


if __name__ == "__main__":
    main()
