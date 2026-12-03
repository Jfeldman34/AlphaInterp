"""Path resolution for the Shortcut experiments.

No directory is written into any script here. Paths come from
configs/shortcut.yaml and configs/alphafold.yaml at the repository root, or
from the environment variable named beside each setting, which takes
precedence for a single run.
"""
import os
import sys

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
AF3_DIR = os.path.join(REPO, "third_party", "alphafold3")

CONFIG_PATH = os.environ.get(
    "ALPHAINTERP_CONFIG", os.path.join(REPO, "configs", "shortcut.yaml"))
AF3_CONFIG_PATH = os.environ.get(
    "AF3_CONFIG", os.path.join(REPO, "configs", "alphafold.yaml"))


def _read(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        sys.exit(f"{path} must map setting names to values.")
    return loaded


# alphafold.yaml supplies model_dir and db_dir; shortcut.yaml wins on a clash.
_CFG = {**_read(AF3_CONFIG_PATH), **_read(CONFIG_PATH)}


def get(key, env=None, required=True):
    """Environment variable first, then the config. `key` may be dotted."""
    val = os.environ.get(env) if env else None
    if not val:
        node = _CFG
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        val = node
    if required and not val:
        hint = f", or set {env} for this run" if env else ""
        sys.exit(f"'{key}' is not set: add it to {CONFIG_PATH}{hint}.")
    return str(val) if val else ""


def cohort(name, kind, env=None, required=True):
    """kind is 'reps', 'exp' or 'diffused'."""
    return get(f"cohorts.{name}.{kind}", env, required)


if __name__ == "__main__":
    # Emit shell assignments so the .sh drivers read the same configuration:
    #     eval "$(python3 _paths.py --cohort novel)"
    import argparse

    ap = argparse.ArgumentParser(description="shell view of the configuration")
    ap.add_argument("--cohort", default="novel")
    args = ap.parse_args()

    print(f'AF3_DIR="{AF3_DIR}"')
    print(f'CODE_DIR="{_HERE}"')
    for var, kind in (("REPS", "reps"), ("EXP", "exp"), ("DIFF", "diffused")):
        print(f'{var}="{cohort(args.cohort, kind, required=False)}"')
    for var, key in (("ANCHORS_DIR", "anchors_dir"),
                     ("INTERVENTIONS_DIR", "interventions_dir"),
                     ("MSA_MANIP_DIR", "msa_manip_dir")):
        print(f'{var}="{get(key, var, required=False)}"')
