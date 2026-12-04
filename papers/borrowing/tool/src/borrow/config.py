"""Where things live, and the thresholds a run uses.

Three layers, later winning over earlier:

  1. the defaults below, which are the values both papers ran at
  2. ~/.borrow/config.yaml (or $BORROW_HOME/config.yaml)
  3. command-line flags

Nothing here is a path into anyone's account. Every path is either set by the
user or discovered on PATH.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import yaml

# Donor admissibility. A donor is admissible when it is structurally similar to
# the target and sequentially unrelated to it, so the target's own homology
# search could not have found it. These are the paper's values.
DEFAULTS = {
    "min_tm": 0.5,            # Foldseek alignment TM-score, donor vs target
    "identity": "global",     # how identity is measured for donor 1: global or fident
    "max_identity": 0.2,      # sequence identity ceiling over aligned columns
    "min_aligned": 30,        # register pairs needed to be worth transplanting
    "min_donor_depth": 100,   # donor alignment rows; a shallow donor has nothing to lend
    "max_shared": 0,          # sequences the two alignments may share
    "alignment_type": 2,      # 2 = 3Di+AA; 0 = 3Di only; 1 = TM-align (needs coordinates)
    "evalue": 10.0,
    "max_seqs": 1000,
    "threads": 8,
    "mode": "stack",          # how two donors share a contested column
}


def home() -> Path:
    return Path(os.environ.get("BORROW_HOME", Path.home() / ".borrow"))


def config_path() -> Path:
    return home() / "config.yaml"


def load() -> dict:
    cfg = dict(DEFAULTS)
    p = config_path()
    if p.is_file():
        user = yaml.safe_load(p.read_text()) or {}
        if not isinstance(user, dict):
            sys.exit(f"{p} should be a mapping of setting to value.")
        unknown = set(user) - set(DEFAULTS) - {"prostt5", "register_script",
                                               "donor_json_glob", "af3_dir",
                                               "foldseek"}
        if unknown:
            print(f"note: ignoring unknown settings in {p}: "
                  f"{', '.join(sorted(unknown))}", file=sys.stderr)
        cfg.update({k: v for k, v in user.items() if k not in unknown})
    return cfg


def apply_flags(cfg: dict, args) -> dict:
    """Flags the user actually passed override the config."""
    for k in list(DEFAULTS) + ["identity2", "prostt5", "register_script", "donor_json_glob",
                               "af3_dir", "foldseek"]:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    return cfg


def need_foldseek(cfg: dict) -> str:
    exe = cfg.get("foldseek") or shutil.which("foldseek")
    if not exe:
        sys.exit("foldseek is not on PATH. Install it "
                 "(https://github.com/steineggerlab/foldseek) or set "
                 "`foldseek: /path/to/foldseek` in " + str(config_path()))
    return str(exe)


def need_prostt5(cfg: dict) -> str:
    """ProstT5 weights, needed to search from sequence alone.

    Foldseek downloads them itself:  foldseek databases ProstT5 <dir> tmp
    """
    p = cfg.get("prostt5")
    if not p:
        sys.exit("Searching from a sequence needs the ProstT5 weights, which turn\n"
                 "the sequence into a 3Di string. Get them once with\n"
                 "    foldseek databases ProstT5 <directory> tmp\n"
                 "then either pass --prostt5 <directory> or set\n"
                 f"    prostt5: <directory>\nin {config_path()}")
    if not Path(p).exists():
        sys.exit(f"ProstT5 weights not found at {p}")
    return str(p)


def write_template() -> Path:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {**DEFAULTS, "prostt5": None, "donor_json_glob": None, "af3_dir": None}
    p.write_text(
        "# borrow settings. Thresholds are the values the paper ran at.\n"
        "# prostt5:        directory holding the ProstT5 weights\n"
        "# donor_json_glob: AF3 json template for donors, with {id}\n"
        "# af3_dir:        checkout of AlphaFold 3, if folding from here\n\n"
        + yaml.safe_dump(body, sort_keys=True))
    return p
