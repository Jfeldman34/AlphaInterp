"""Fold the transplanted inputs with AlphaFold 3.

Optional: `borrow run` stops at the AF3 inputs unless asked to fold, since many
people will want to submit them to their own scheduler.

The inputs already carry the alignment, so the data pipeline is skipped. The
settings match both papers: one seed, one diffusion sample, and a single trunk
pass (num_recycles = 0, which is num_iter = 1).

AlphaFold 3 and its weights are not distributed with this package. Running it
means accepting DeepMind's model terms of use.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def af3_command(af3_dir, input_json, out_dir, *, model_dir=None, db_dir=None,
                num_recycles=0, num_diffusion_samples=1, extra=()):
    run_py = Path(af3_dir) / "run_alphafold.py"
    if not run_py.is_file():
        sys.exit(f"No run_alphafold.py under {af3_dir}. Point --af3-dir at an "
                 f"AlphaFold 3 checkout.")
    cmd = [sys.executable, str(run_py),
           f"--json_path={input_json}",
           f"--output_dir={out_dir}",
           "--norun_data_pipeline",
           f"--num_recycles={num_recycles}",
           f"--num_diffusion_samples={num_diffusion_samples}"]
    if model_dir:
        cmd.append(f"--model_dir={model_dir}")
    if db_dir:
        cmd.append(f"--db_dir={db_dir}")
    return cmd + list(extra)


def fold_all(af3_dir, inputs, out_dir, *, model_dir=None, db_dir=None,
             dry_run=False, **kw):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for p in inputs:
        cmd = af3_command(af3_dir, p, out_dir, model_dir=model_dir,
                          db_dir=db_dir, **kw)
        print("+ " + " ".join(cmd), file=sys.stderr)
        if not dry_run:
            subprocess.run(cmd, check=True)
        done.append(p)
    return done
