#!/usr/bin/env python3
"""
af3_swap.py -- magnitude/direction swap at checkpoint B (CAUSAL covariation test).

Exp 4 showed shuffling the MSA rotates the DIRECTION of the module's write
(77% of the change) while mostly preserving its MAGNITUDE, and that this
degrades the fold. That is correlational. This hook makes it causal by folding
hybrid states that cross the two components.

The module's write at B is  M = B - A  (A is pre-MSA-module, B is post). Split
per cell into magnitude r = ||M_ij|| and unit direction u = M_ij/||M_ij||. From
two arms -- control (real MSA) and shuffle (covariation destroyed) -- build:

    cc : r_control * u_control   -> must reproduce the CONTROL fold  (validation)
    ss : r_shuffle * u_shuffle   -> must reproduce the SHUFFLE fold  (validation)
    cs : r_control * u_shuffle   -> real magnitudes, corrupted directions
    sc : r_shuffle * u_control   -> corrupted magnitudes, real directions

All four are injected on the SAME baseline A_control and folded from the SAME
no-MSA base, so the single representation and everything else are identical; only
the pair magnitude/direction mix differs. Whichever fold each hybrid tracks tells
us which component carries the covariation information:

    cs behaves shuffled AND sc behaves control -> DIRECTION carries it
    cs behaves control  AND sc behaves shuffled -> MAGNITUDE carries it
    both intermediate                           -> both contribute
    both fail                                    -> the two are an inseparable code

USAGE (folded as a NO-MSA run; hook injects the full hybrid B):
    AF3_PAIR_HOOK=af3_swap.apply
    AF3_EMPTY_MSA=1
    AF3_PROTEIN=7NAZ
    AF3_SWAP_MODE=cc|ss|cs|sc
    AF3_SWAP_PCT=90|99
    AF3_SHUF_ROOT=/.../msa_perturbations/msa_shuffle_structures

VALIDATION (run first, per protein): cc must reproduce the control fold and ss
the shuffle fold. If either fails, the injection is wrong and nothing else counts.
"""
import os
import sys
import glob

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _paths

try:
    import jax.numpy as jnp
except ImportError:
    jnp = np

SHUF_ROOT = _paths.get("shuffle_reps", "AF3_SHUF_ROOT")
_CACHE = {}


def _npz(tag):
    h = glob.glob(os.path.join(SHUF_ROOT, tag, "*_embeddings",
                               "*_intermediates.npz"))
    return h[0] if h else None


def _load_AB(tag):
    """(A_pair, B_pair) for a shuffle-dataset run tag, float32 numpy, cached."""
    if tag in _CACHE:
        return _CACHE[tag]
    f = _npz(tag)
    if f is None:
        raise FileNotFoundError(f"no intermediates for {tag} under {SHUF_ROOT}")
    z = np.load(f)
    A = z["checkpoint_a_pair"].astype(np.float32)
    B = z["checkpoint_b_pair"].astype(np.float32)
    _CACHE[tag] = (A, B)
    return A, B


def _mag_dir(M):
    """per-cell magnitude (L,L,1) and unit direction (L,L,C)."""
    r = np.linalg.norm(M, axis=-1, keepdims=True)          # (L,L,1)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = M / r
    u = np.nan_to_num(u)                                    # zero cells -> 0
    return r, u


def apply(pair_activations, batch=None):
    """Called at checkpoint B during a NO-MSA fold. Adds the increment
    (target_B - B_noMSA) so the tensor entering the trunk becomes target_B.
    Matches the validated af3_interventions pattern: build the target in numpy,
    subtract the saved no-MSA B, add the padded increment to the live tracer."""
    mode = os.environ.get("AF3_SWAP_MODE")
    if not mode:
        return pair_activations
    prot = os.environ["AF3_PROTEIN"]
    pct = os.environ.get("AF3_SWAP_PCT", "99")

    Ac, Bc = _load_AB(f"{prot}_control")
    As, Bs = _load_AB(f"{prot}_shuffle_{pct}pct")

    Mc = Bc - Ac
    Ms = Bs - As
    rc, uc = _mag_dir(Mc)
    rs, us = _mag_dir(Ms)

    if mode == "cc":
        Mh = rc * uc
    elif mode == "ss":
        Mh = rs * us
    elif mode == "cs":
        Mh = rc * us
    elif mode == "sc":
        Mh = rs * uc
    else:
        raise ValueError(f"unknown AF3_SWAP_MODE {mode}")

    target_B = Ac + Mh                          # A_control shared by all modes

    # the no-MSA base's saved B: this fold IS a no-MSA run, so the live tensor at
    # B equals this. Increment = target - B_noMSA turns the live tensor into
    # target_B when added. The no-MSA B is the control-arm's own no-MSA... but
    # the shuffle dataset has no separate no-MSA run. However, note A IS the
    # pre-MSA-module state and is identical to what a no-MSA fold produces at A
    # (verified: A_control==A_shuffle). In a NO-MSA fold the module writes its
    # no-MSA value, so the live B = B_noMSA. We inject target - B_noMSA. We must
    # therefore load B_noMSA. If a dedicated no-MSA run is unavailable in the
    # shuffle set, fall back to REPLACING the region (valid because evoformer
    # passes B straight to the trunk; see af3_replay).
    Bn = _load_nomsa_B(prot)
    L = target_B.shape[0]
    live = pair_activations.shape
    n = min(L, live[0])

    if Bn is not None:
        increment = (target_B - Bn).astype(np.float32)
        pad = np.zeros(live, np.float32)
        pad[:n, :n, :] = increment[:n, :n, :]
        print(f"[swap] {prot} mode={mode} pct={pct} ADD L={L} live={tuple(live)} "
              f"||incr||={float(np.linalg.norm(increment)):.1f} "
              f"||Mc||={float(np.linalg.norm(Mc)):.1f} "
              f"||Ms||={float(np.linalg.norm(Ms)):.1f}", flush=True)
        return pair_activations + jnp.asarray(pad, dtype=pair_activations.dtype)

    # fallback: replace the injected region with target_B directly
    pad = np.zeros(live, np.float32)
    pad[:n, :n, :] = target_B[:n, :n, :]
    mask = np.zeros(live, np.float32)
    mask[:n, :n, :] = 1.0
    jmask = jnp.asarray(mask, dtype=pair_activations.dtype)
    jtarget = jnp.asarray(pad, dtype=pair_activations.dtype)
    print(f"[swap] {prot} mode={mode} pct={pct} REPLACE L={L} live={tuple(live)} "
          f"||target_B||={float(np.linalg.norm(target_B)):.1f} "
          f"||Mc||={float(np.linalg.norm(Mc)):.1f} "
          f"||Ms||={float(np.linalg.norm(Ms)):.1f}", flush=True)
    return pair_activations * (1.0 - jmask) + jtarget * jmask


def _load_nomsa_B(prot):
    """Saved no-MSA B for this protein, if a no-MSA run exists in the general
    reps dir. Returns None if unavailable (hook then falls back to replace)."""
    reps_nomsa = os.environ.get("AF3_REPS_NOMSA", "")
    if not reps_nomsa:
        return None
    h = glob.glob(os.path.join(reps_nomsa, prot, "*_embeddings",
                               "*_intermediates.npz"))
    if not h:
        return None
    try:
        return np.load(h[0])["checkpoint_b_pair"].astype(np.float32)
    except Exception:
        return None

