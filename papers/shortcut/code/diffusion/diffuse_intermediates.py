import os, glob, pathlib, time, traceback, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _paths
import pandas as pd
import jax
import jax.numpy as jnp
import haiku as hk
from zipfile import BadZipFile

sys.argv = sys.argv[:1]

# ------------------------------------------------------------
# paths / config
# ------------------------------------------------------------

BASE = _paths.get("diffusion.base", "DIFF_BASE")
MODEL_DIR = _paths.get("model_dir", "AF3_MODEL_DIR")
OUT_DIR = _paths.get("diffusion.out", "DIFF_OUT")
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# SHARDING -- makes concurrent instances safe.
#
# Every instance builds the SAME sorted domain list, so without sharding they
# all start at index 0 and race each other through it: the same expensive
# diffusion gets computed several times over, and two processes can be inside
# write() for one path at once. Striding by SHARD/NSHARD gives each instance a
# disjoint subset, so N jobs do N times the work rather than the same work N
# times.
#
#   SHARD=0 NSHARD=4 python diffuse_intermediates.py
#   SHARD=1 NSHARD=4 python diffuse_intermediates.py   ... etc
#
# One instance per GPU: each loads AF3 params onto jax.devices()[0], so several
# on a single device will exhaust its memory.
# ------------------------------------------------------------
SHARD = int(os.environ.get("SHARD", "0"))
NSHARD = int(os.environ.get("NSHARD", "1"))

# KEEPING old notebook indexing convention intentionally.
# b14 = bp[14], etc.
BLOCKS = [14, 18, 24, 30, 36, 40, 44]

STEPS = 50
SEED = 0

# ------------------------------------------------------------
# AF3 imports / runner
# ------------------------------------------------------------

sys.path.insert(0, _paths.AF3_DIR)

import run_alphafold as raf
from alphafold3.model import model, feat_batch
from alphafold3.model.network import diffusion_head
from alphafold3.model.components import utils
from alphafold3.data import featurisation
from alphafold3.constants import chemical_components
from alphafold3.common import folding_input

runner = raf.ModelRunner(
    config=raf.make_model_config(return_embeddings=True),
    device=jax.devices()[0],
    model_dir=pathlib.Path(MODEL_DIR),
)

params = runner.model_params
mcfg = runner._model_config

# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------

def load_intermediates(dom, min_blocks=48, min_age=30):
    fs = glob.glob(
        os.path.join(
            BASE,
            dom.replace(":", "_"),
            "*_embeddings",
            "*_intermediates.npz",
        )
    )

    if not fs:
        return None

    f = fs[0]

    if time.time() - os.path.getmtime(f) < min_age:
        return None

    try:
        dd = np.load(f)

        if "pairformer_block_pair" not in dd:
            return None

        if "pairformer_block_single" not in dd:
            return None

        if dd["pairformer_block_pair"].shape[0] < min_blocks:
            return None

        return dd

    except (BadZipFile, EOFError, ValueError, OSError):
        return None


def build_diffuser(mc, batch, n_samples=1, steps=STEPS):

    def fn(pair, single):
        return model.Model(mc)(
            batch,
            diffuse_reps={
                "pair": pair,
                "single": single,
            },
            sample_config=diffusion_head.SampleConfig(
                steps=steps,
                num_samples=n_samples,
            ),
        )

    return hk.transform(fn)


def process_domain(dom):

    safe = dom.replace(":", "_")
    dom_out = os.path.join(OUT_DIR, safe)
    os.makedirs(dom_out, exist_ok=True)

    d = load_intermediates(dom)

    if d is None:
        return 0, "no reps"

    bp = d["pairformer_block_pair"].astype(np.float32)
    bs = d["pairformer_block_single"].astype(np.float32)

    # --------------------------------------------------------
    # Determine which recycle checkpoints are available
    # --------------------------------------------------------

    has_full_c = (
        "checkpoint_c_pair_all" in d
        and "checkpoint_c_single_all" in d
    )

    has_c1 = (
        "checkpoint_c1_pair" in d
        and "checkpoint_c1_single" in d
    )

    has_cn = (
        "checkpoint_cn_pair" in d
        and "checkpoint_cn_single" in d
    )

    # --------------------------------------------------------
    # load input JSON
    # --------------------------------------------------------

    dj = glob.glob(
        os.path.join(
            BASE,
            safe,
            "*_data.json",
        )
    )

    if not dj:
        return 0, "no data.json"

    fi = list(
        folding_input.load_fold_inputs_from_path(
            pathlib.Path(dj[0])
        )
    )[0]

    ccd = chemical_components.Ccd()

    ex_raw = featurisation.featurise_input(
        fold_input=fi,
        buckets=None,
        ccd=ccd,
        verbose=False,
    )[0]

    ex_strip = jax.tree_util.tree_map(
        jnp.asarray,
        utils.remove_invalidly_typed_feats(ex_raw),
    )

    batch_diff = feat_batch.Batch.from_data_dict(ex_strip)
    batch_cif = feat_batch.Batch.from_data_dict(ex_raw)

    if batch_diff.num_res != bp.shape[1]:
        return (
            0,
            f"size mismatch batch {batch_diff.num_res} "
            f"vs reps {bp.shape[1]}"
        )

    diff = build_diffuser(
        mcfg,
        batch_diff,
    )

    # --------------------------------------------------------
    # write one diffused representation
    # --------------------------------------------------------

    def write(tag, pair, single):

        path = os.path.join(
            dom_out,
            f"{tag}.cif",
        )

        if os.path.exists(path):
            return False

        out = diff.apply(
            params,
            jax.random.PRNGKey(SEED),
            jnp.asarray(pair, jnp.float32),
            jnp.asarray(single, jnp.float32),
        )

        ap = np.asarray(
            jax.block_until_ready(out)["atom_positions"]
        )[0]

        struc = model.get_predicted_structure(
            result={
                "diffusion_samples": {
                    "atom_positions": ap
                }
            },
            batch=batch_cif,
        )

        # ATOMIC WRITE. The existence check above is check-then-act: with
        # concurrent instances two processes can both find the file missing and
        # both open it for writing, interleaving output into a truncated CIF.
        # Writing to a pid-unique temp file and renaming means a reader sees
        # either the old file or the complete new one, never a partial one.
        # (Sharding should prevent the collision in the first place; this makes
        # the failure impossible rather than unlikely.)
        tmp = f"{path}.tmp.{os.getpid()}"

        with open(tmp, "w") as f:
            f.write(struc.to_mmcif())

        os.replace(tmp, path)

        return True

    n = 0

    # --------------------------------------------------------
    # Pairformer blocks
    # --------------------------------------------------------

    for k in BLOCKS:

        if k < bp.shape[0]:

            if write(
                f"b{k}",
                bp[k],
                bs[k],
            ):
                n += 1

    # --------------------------------------------------------
    # Recycle checkpoints
    # --------------------------------------------------------

    if has_full_c:

        # New/richer files:
        # C1, C2, C3, ... CN

        cp = d["checkpoint_c_pair_all"].astype(np.float32)
        cs = d["checkpoint_c_single_all"].astype(np.float32)

        for i in range(cp.shape[0]):

            if i == cp.shape[0] - 1:
                tag = "CN"
            else:
                tag = f"C{i + 1}"

            if write(
                tag,
                cp[i],
                cs[i],
            ):
                n += 1

        mode = f"full C trajectory ({cp.shape[0]} checkpoints)"

    else:

        # Older files:
        # only C1 and CN

        if has_c1:

            if write(
                "C1",
                d["checkpoint_c1_pair"],
                d["checkpoint_c1_single"],
            ):
                n += 1

        if has_cn:

            if write(
                "CN",
                d["checkpoint_cn_pair"],
                d["checkpoint_cn_single"],
            ):
                n += 1

        if has_c1 and has_cn:
            mode = "C1+CN only"
        elif has_c1:
            mode = "C1 only"
        elif has_cn:
            mode = "CN only"
        else:
            mode = "no C checkpoints"

    return n, mode


# ------------------------------------------------------------
# run over all domains
# ------------------------------------------------------------

doms_all = sorted(
    dd.replace("_", ":", 1)
    for dd in os.listdir(BASE)
    if os.path.isdir(os.path.join(BASE, dd))
)

doms = doms_all[SHARD::NSHARD]

print(
    f"{len(doms_all)} domains total; "
    f"shard {SHARD}/{NSHARD} takes {len(doms)}",
    flush=True,
)

log = []

for i, dom in enumerate(doms):

    t0 = time.time()

    try:

        n, msg = process_domain(dom)

    except Exception as e:

        n = 0
        msg = f"ERROR {type(e).__name__}: {e}"

        traceback.print_exc(limit=1)

    elapsed = round(
        time.time() - t0,
        1,
    )

    log.append(
        dict(
            dom=dom,
            written=n,
            msg=msg,
            secs=elapsed,
        )
    )

    print(
        f"[{i + 1}/{len(doms)}] "
        f"{dom}: "
        f"{n} cifs, "
        f"{msg}, "
        f"{elapsed:.0f}s",
        flush=True,
    )


# per-shard log so concurrent instances do not overwrite each other's
pd.DataFrame(log).to_csv(
    os.path.join(
        OUT_DIR,
        f"diffusion_log_shard{SHARD}of{NSHARD}.csv",
    ),
    index=False,
)

print("done; log written", flush=True)