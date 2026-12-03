#!/usr/bin/env python3
"""
af3_interventions.py -- causal interventions on the pair representation at B.

HOW IT WORKS
------------
evoformer.py records checkpoint_b_pair and then passes pair_activations STRAIGHT
into pairformer_stack with nothing in between, so replacing the tensor at that
point is exactly equivalent to replacing what enters the 48-block trunk. A hook
there calls apply() below; everything downstream -- all 48 blocks and the
diffusion module -- then responds to the modified representation, and is captured
by the extraction machinery that already exists.

    AF3_PAIR_HOOK=af3_interventions.apply
    AF3_PROTEIN=7AD5
    AF3_INTERV=alpha_scale
    AF3_ALPHA=0.5
    AF3_REPS_MSA=/.../novel_monomer_structures
    AF3_REPS_NOMSA=/.../novel_monomer_structures/_nomsa

The run must be the noMSA arm (no MSA in the input), because every intervention
is defined as "start from B_noMSA and add back some part of the MSA's
contribution". Delta = B_MSA - B_noMSA is the evolutionary increment; each
intervention re-adds a chosen SUBSET or SCALING of it.

CONTROLS THAT MUST HOLD
-----------------------
    alpha = 0   -> must reproduce the plain noMSA run exactly
    alpha = 1   -> must reproduce the plain MSA run exactly
If either fails, the injection is wrong and nothing else is interpretable. Run
these two first.

INTERVENTIONS
-------------
alpha_scale      B_noMSA + alpha * Delta. Dose-response: is the MSA signal used
                 linearly? Does alpha = 2 help or does the trunk saturate?
top_pairs        Re-add Delta only for the top-k pairs by ||Delta||. If 5% of
                 pairs recovers most of the structure the contribution is sparse
                 -- which would contradict the diffuse write measured at B.
long_range       Re-add Delta only for |i-j| >= 24 (or only short-range).
strand_pairs     Re-add Delta only for strand-strand pairs (DSSP). The direct
                 causal test of the beta-specificity claim.
shuffle          Permute Delta among pairs, preserving its magnitude
                 distribution. If structure survives, placement is irrelevant and
                 only the magnitude matters. This is the key null.
contact_axis     Keep only Delta's component ALONG the model's own contact axis,
                 or only the orthogonal remainder. Causal version of the
                 direction analysis.
noise            Replace Delta with random vectors of matched norm. Controls for
                 "any perturbation of this size helps".
zero_pairs       Ablate chosen pairs of B_noMSA entirely (set to zero) rather
                 than re-adding anything.
"""

import os
import glob
import numpy as np

try:
    import jax.numpy as jnp
except ImportError:                      # allows offline testing
    jnp = np

_CACHE = {}


# ---------------------------------------------------------------- loading
def _find_npz(root, prot):
    h = glob.glob(os.path.join(root, prot, "*_embeddings", "*_intermediates.npz"))
    return h[0] if h else None


def _load_B(prot):
    """(B_MSA, B_noMSA) at checkpoint B, as float32 numpy."""
    key = ("B", prot)
    if key in _CACHE:
        return _CACHE[key]
    rm = os.environ["AF3_REPS_MSA"]
    rn = os.environ["AF3_REPS_NOMSA"]
    fm, fn = _find_npz(rm, prot), _find_npz(rn, prot)
    if fm is None or fn is None:
        raise FileNotFoundError(f"intermediates not found for {prot}")
    Bm = np.load(fm)["checkpoint_b_pair"].astype(np.float32)
    Bn = np.load(fn)["checkpoint_b_pair"].astype(np.float32)
    if Bm.shape != Bn.shape:
        raise ValueError(f"shape mismatch {Bm.shape} vs {Bn.shape}")
    _CACHE[key] = (Bm, Bn)
    return Bm, Bn


def _load_final_pair(prot, arm="MSA"):
    """Final-block pair rep, used to define the model's own contact axis."""
    root = os.environ["AF3_REPS_MSA" if arm == "MSA" else "AF3_REPS_NOMSA"]
    f = _find_npz(root, prot)
    z = np.load(f)
    return z["pairformer_block_pair"][-1].astype(np.float32)


def _dssp_strand_mask(prot, L):
    """Boolean (L,) strand mask from the native structure, or None."""
    cif_dir = os.environ.get("AF3_EXP_DIR")
    if not cif_dir:
        return None
    path = os.path.join(cif_dir, f"{prot}.cif")
    if not os.path.exists(path):
        return None
    try:
        import biotite.structure.io.pdbx as pdbx
        import biotite.structure as struc
        arr = pdbx.get_structure(pdbx.CIFFile.read(path), model=1)
        arr = arr[struc.filter_amino_acids(arr)]
        best, bn = None, -1
        for ch in np.unique(arr.chain_id):
            s = arr[arr.chain_id == ch]
            n = len(np.unique(s.res_id))
            if n > bn:
                best, bn = s, n
        sse = struc.annotate_sse(best)
        m = np.array([s == "b" for s in sse])
        out = np.zeros(L, bool)
        out[:min(L, len(m))] = m[:min(L, len(m))]
        return out
    except Exception:
        return None


# ---------------------------------------------------------------- masks
def _pair_mask(kind, L, delta, prot):
    """(L,L) boolean mask selecting which pairs receive the re-added Delta."""
    ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    sep = np.abs(ii - jj)
    min_sep = int(os.environ.get("AF3_MIN_SEP", 6))

    if kind == "all":
        return sep >= min_sep
    if kind == "long_range":
        return sep >= int(os.environ.get("AF3_LR_SEP", 24))
    if kind == "short_range":
        return (sep >= min_sep) & (sep < int(os.environ.get("AF3_LR_SEP", 24)))
    if kind == "top_pairs":
        frac = float(os.environ.get("AF3_TOP_FRAC", 0.05))
        n = np.linalg.norm(delta, axis=-1)
        valid = sep >= min_sep
        vals = n[valid]
        if vals.size == 0:
            return valid
        thr = np.quantile(vals, 1.0 - frac)
        return valid & (n >= thr)
    if kind == "bottom_pairs":
        frac = float(os.environ.get("AF3_TOP_FRAC", 0.05))
        n = np.linalg.norm(delta, axis=-1)
        valid = sep >= min_sep
        thr = np.quantile(n[valid], frac)
        return valid & (n <= thr)
    if kind == "strand_pairs":
        s = _dssp_strand_mask(prot, L)
        if s is None:
            raise RuntimeError("strand_pairs needs AF3_EXP_DIR and biotite")
        return (sep >= min_sep) & s[:, None] & s[None, :]
    if kind == "random_matched":
        # Size-matched random control for strand_pairs: the same NUMBER of pairs,
        # chosen at random. Without this, a low strand_pairs recovery cannot be
        # distinguished from "few pairs were touched".
        st = _dssp_strand_mask(prot, L)
        if st is None:
            raise RuntimeError("random_matched needs AF3_EXP_DIR and biotite")
        target = ((sep >= min_sep) & st[:, None] & st[None, :])
        n_target = int(np.triu(target, min_sep).sum())
        valid = np.triu(sep >= min_sep, min_sep)
        vi, vj = np.where(valid)
        rng = np.random.default_rng(int(os.environ.get("AF3_SEED", 0)))
        pick = rng.choice(len(vi), size=min(n_target, len(vi)), replace=False)
        out = np.zeros((L, L), bool)
        out[vi[pick], vj[pick]] = True
        return out | out.T

    if kind == "nonstrand_pairs":
        s = _dssp_strand_mask(prot, L)
        if s is None:
            raise RuntimeError("nonstrand_pairs needs AF3_EXP_DIR and biotite")
        return (sep >= min_sep) & ~(s[:, None] & s[None, :])
    raise ValueError(f"unknown mask {kind}")


# ---------------------------------------------------------------- core
def _build(prot, kind, Bm, Bn):
    delta = Bm - Bn
    L = Bn.shape[0]
    alpha = float(os.environ.get("AF3_ALPHA", 1.0))
    rng = np.random.default_rng(int(os.environ.get("AF3_SEED", 0)))

    # ---- dose-response over the whole difference
    if kind == "alpha_scale":
        return Bn + alpha * delta

    # ---- re-add Delta only on a chosen subset of pairs
    if kind in ("top_pairs", "bottom_pairs", "long_range", "short_range",
                "strand_pairs", "nonstrand_pairs", "all_pairs"):
        mask_kind = "all" if kind == "all_pairs" else kind
        m = _pair_mask(mask_kind, L, delta, prot)
        m = m | m.T                                   # symmetric selection
        # The pair representation is not itself symmetric, but the intervention
        # must not INTRODUCE asymmetry beyond what is already there: symmetrise
        # the re-added increment so (i,j) and (j,i) receive the same change.
        add = delta * m[..., None]
        add = 0.5 * (add + np.transpose(add, (1, 0, 2)))
        return Bn + alpha * add

    # ---- null: same magnitudes, wrong places
    if kind == "shuffle":
        m = _pair_mask("all", L, delta, prot)
        iu = np.triu_indices(L, int(os.environ.get("AF3_MIN_SEP", 6)))
        d = delta[iu]
        perm = rng.permutation(len(d))
        shuffled = np.zeros_like(delta)
        shuffled[iu] = d[perm]
        shuffled = shuffled + np.transpose(shuffled, (1, 0, 2))
        return Bn + alpha * shuffled

    # ---- null: any perturbation of the same size
    if kind == "noise":
        n = np.linalg.norm(delta, axis=-1, keepdims=True)
        r = rng.normal(size=delta.shape).astype(np.float32)
        r /= (np.linalg.norm(r, axis=-1, keepdims=True) + 1e-8)
        pert = r * n
        pert = 0.5 * (pert + np.transpose(pert, (1, 0, 2)))
        return Bn + alpha * pert

    # ---- keep only the component along (or orthogonal to) the contact axis
    if kind in ("contact_axis_only", "contact_axis_removed"):
        P = _load_final_pair(prot, "MSA")
        exp_dir = os.environ.get("AF3_EXP_DIR")
        c = None
        if exp_dir:
            try:
                from Bio.PDB import MMCIFParser  # noqa
            except Exception:
                pass
        # define the axis from the model's own final representation:
        # high-norm pairs vs low-norm pairs
        nrm = np.linalg.norm(P, axis=-1)
        iu = np.triu_indices(L, int(os.environ.get("AF3_MIN_SEP", 6)))
        v = nrm[iu]
        hi = v >= np.quantile(v, 0.90)
        lo = v <= np.quantile(v, 0.50)
        c = P[iu][hi].mean(0) - P[iu][lo].mean(0)
        c = c / (np.linalg.norm(c) + 1e-8)
        proj = (delta @ c)[..., None] * c
        return Bn + alpha * (proj if kind == "contact_axis_only"
                             else delta - proj)

    # ---- ablate pairs of the noMSA representation entirely
    if kind.startswith("zero_"):
        m = _pair_mask(kind[len("zero_"):], L, delta, prot)
        m = m | m.T
        out = Bn.copy()
        out[m] = 0.0
        return out

    raise ValueError(f"unknown intervention {kind}")


def apply(pair_activations, batch=None):
    """
    Called from evoformer.py at checkpoint B.

    IMPORTANT: this runs INSIDE a jitted, traced function (Evoformer.__call__ is
    under hk.transform and is executed within fori_loop for recycling), so
    `pair_activations` is a TRACER, not a concrete array. Converting it with
    np.asarray raises TracerArrayConversionError. Everything touching it must
    therefore be jax.numpy.

    The saved B tensors are concrete numpy arrays loaded from disk, so the
    intervention is precomputed in numpy and then applied to the traced tensor
    with a single jnp operation.

    The live tensor is also PADDED (e.g. 256x256 for a 125-residue protein), so
    the precomputed increment is zero-padded to match before being added.
    """
    kind = os.environ.get("AF3_INTERV")
    if not kind:
        return pair_activations

    prot = os.environ["AF3_PROTEIN"]
    Bm, Bn = _load_B(prot)                       # concrete numpy, shape (L,L,C)
    L, C = Bn.shape[0], Bn.shape[-1]

    # Build the intervened tensor in numpy (all concrete), then form the
    # INCREMENT relative to the unmodified saved B_noMSA. Adding an increment
    # avoids assuming the live tensor equals the saved one bit-for-bit.
    new_B = _build(prot, kind, Bm, Bn)
    increment = (new_B - Bn).astype(np.float32)

    # pad the increment to the live (padded) shape
    live_shape = pair_activations.shape
    pad = np.zeros(live_shape, dtype=np.float32)
    n = min(L, live_shape[0])
    pad[:n, :n, :] = increment[:n, :n, :]

    print(f"[intervention] {prot} {kind} "
          f"alpha={os.environ.get('AF3_ALPHA','1.0')} "
          f"saved_L={L} live={tuple(live_shape)} "
          f"||increment||={float(np.linalg.norm(increment)):.3f}", flush=True)

    # single traced operation: add a constant to the tracer
    return pair_activations + jnp.asarray(pad, dtype=pair_activations.dtype)