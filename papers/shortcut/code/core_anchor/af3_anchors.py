#!/usr/bin/env python3
"""
af3_anchors.py -- progressive anchor injection (SUFFICIENCY).

WHY SUFFICIENCY, NOT NECESSITY
------------------------------
Knockout found nothing, and the knockout results explain why:

    revert 10 / 25 / 50% of ALL pairs to no-MSA values   TM 0.957 / 0.954 / 0.956
    revert 75%                                            TM 0.907
    revert 100%                                           TM 0.422  (== no MSA)
    revert 100% of LONG-RANGE pairs                       TM 0.955  (no damage)
    delete a whole beta strand's pair context             TM 0.949-0.957
    scattered vs spatial sphere vs sequence segment       no difference at any size

    but ZEROING the same entries                          TM 0.242, lDDT 0.014
    and randomising them                                  TM 0.250, lDDT 0.017
    -- both WORSE than having no MSA at all (TM 0.367)

So the representation is not fragile to LOSING evolutionary information; it is
fragile to receiving INVALID information. The no-MSA representation is a coherent
alternative the trunk can fold from; zeros are not. The MSA does not supply
necessary constraints, it SELECTS among viable ones -- which is why ten sequences
suffice, and why no subset is necessary.

The remaining question is therefore how FEW anchors are sufficient, and which.
The one data point so far: injecting the top 1% of pairs by ||Delta|| gave
TM 0.643 from a 0.367 floor, using a selection rule we know is poor.

WHAT THIS SCRIPT DOES
---------------------
Starts from the no-MSA representation and adds back the MSA's contribution for a
SELECTED SUBSET, at a chosen strength.

    AF3_ANC_LEVEL=residue|pair    add whole rows+columns, or individual pairs
    AF3_ANC_RULE=<see below>
    AF3_ANC_N=10                  how many residues / pairs
    AF3_ANC_ALPHA=1.0             strength (1.0 = the true MSA value)
    AF3_ANC_SEED=0                for random rules and set resampling
    AF3_ANC_SETID=0               which of several equal-sized sets to use, so
                                  "how many" can be separated from "which ones"

RULES
    conserved    lowest-entropy MSA columns
    early        resolve first in the diffused structures (per-residue lDDT of an
                 early checkpoint against CN, superposition-free)
    coevolving   highest APC-corrected MI  (pair level: the top MI PAIRS)
    delta        largest ||B_MSA - B_noMSA||   (expected to underperform)
    contacts     native long-range contacts, ranked by burial
    random       CONTROL. Every rule is meaningless without it at the same N.

ALSO SUPPORTS SYNTHETIC ANCHORS
    AF3_ANC_SYNTH=1   inject beta * c_hat at the selected pairs instead of the
                      real Delta, where c is the mean MSA difference direction.
                      No MSA numbers are used at all -- only the knowledge of
                      which residues touch. If this folds the protein, a contact
                      map substitutes for an alignment.
"""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _paths

try:
    import jax.numpy as jnp
except ImportError:
    jnp = np

LONG_SEP = int(os.environ.get("AF3_ANC_LONG_SEP", 24))
CONTACT_THRESH = 8.0
AA = "ACDEFGHIKLMNPQRSTVWY-"
aa_idx = {c: i for i, c in enumerate(AA)}
GAP = 20
AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
       "MSE"}
_CACHE = {}


# ---------------------------------------------------------------- loading
def _npz(root, prot):
    h = glob.glob(os.path.join(root, prot, "*_embeddings", "*_intermediates.npz"))
    return h[0] if h else None


def _load_B(prot):
    k = ("B", prot)
    if k not in _CACHE:
        fm = _npz(os.environ["AF3_REPS_MSA"], prot)
        fn = _npz(os.environ["AF3_REPS_NOMSA"], prot)
        _CACHE[k] = (np.load(fm)["checkpoint_b_pair"].astype(np.float32),
                     np.load(fn)["checkpoint_b_pair"].astype(np.float32))
    return _CACHE[k]


def _read_ca(path):
    import gemmi
    st = gemmi.read_structure(str(path))
    best = None
    for ch in st[0]:
        xyz = []
        for r in ch:
            if r.name.upper() not in AA3:
                continue
            for a in r:
                if a.name.strip() == "CA":
                    xyz.append((a.pos.x, a.pos.y, a.pos.z))
                    break
        if best is None or len(xyz) > len(best):
            best = xyz
    return np.asarray(best, np.float32) if best else None


def _load_msa(prot):
    k = ("msa", prot)
    if k in _CACHE:
        return _CACHE[k]
    out = None
    fs = glob.glob(os.path.join(os.environ["AF3_REPS_MSA"], prot, "*_data.json"))
    if fs:
        try:
            data = json.load(open(fs[0]))
            for se in data.get("sequences", []):
                pr = se.get("protein")
                if not pr or not pr.get("unpairedMsa"):
                    continue
                seqs, cur = [], []
                for line in pr["unpairedMsa"].strip().split("\n"):
                    if line.startswith(">"):
                        if cur:
                            seqs.append("".join(cur)); cur = []
                    else:
                        cur.append(line)
                if cur:
                    seqs.append("".join(cur))
                rows = [[aa_idx.get(c.upper(), GAP) for c in s if not c.islower()]
                        for s in seqs]
                if rows:
                    L0 = len(rows[0])
                    rows = [r for r in rows if len(r) == L0]
                    out = np.asarray(rows, np.int8)
                break
        except Exception:
            out = None
    _CACHE[k] = out
    return out


def _apc_mi(prot, L):
    k = ("mi", prot, L)
    if k in _CACHE:
        return _CACHE[k]
    msa = _load_msa(prot)
    if msa is None:
        raise RuntimeError("no MSA")
    if msa.shape[0] > 2000:
        msa = msa[np.random.default_rng(0).choice(msa.shape[0], 2000, replace=False)]
    n = min(L, msa.shape[1])
    m = msa[:, :n]
    N, q = m.shape[0], len(AA)
    oh = np.zeros((N, n, q), np.float32)
    oh[np.arange(N)[:, None], np.arange(n)[None, :], m] = 1.0
    f = oh.mean(0)
    flat = oh.reshape(N, n * q)
    j = ((flat.T @ flat) / N).reshape(n, q, n, q)
    ind = f[:, :, None, None] * f[None, None, :, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = j * np.log((j + 1e-9) / (ind + 1e-9))
    MI = np.where(j > 0, t, 0.0).sum(axis=(1, 3))
    np.fill_diagonal(MI, 0.0)
    mi_ = MI.mean(1)
    MI = MI - np.outer(mi_, mi_) / (MI.mean() + 1e-9)
    np.fill_diagonal(MI, 0.0)
    full = np.zeros((L, L), np.float32)
    full[:n, :n] = MI
    _CACHE[k] = full
    return full


def _model_ca(prot, L):
    root = _paths.cohort("novel", "diffused", "AF3_DIFFUSED_DIR")
    ca = _read_ca(os.path.join(root, prot, "CN.cif"))
    if ca is None:
        # fall back to the fully-recycled full-MSA model in the reps dir. Not
        # every protein has a diffused CN.cif (e.g. the similar cohort), but the
        # reps-dir model is the same fold and is fine for computing burial and
        # long-range contacts, which is all the contacts/buried rules need.
        reps = os.environ.get("AF3_REPS_MSA", "")
        for cand in glob.glob(os.path.join(reps, prot, "*", "*model.cif")) + \
                glob.glob(os.path.join(reps, prot, "*model.cif")):
            ca = _read_ca(cand)
            if ca is not None:
                break
    return ca[:L] if ca is not None else None


# ---------------------------------------------------------------- rankings
def residue_scores(prot, L, rule, rng):
    if rule == "random":
        return rng.random(L)
    if rule == "delta":
        Bm, Bn = _load_B(prot)
        d = np.linalg.norm(Bm - Bn, axis=-1)
        s = np.zeros(L); n = min(L, d.shape[0]); s[:n] = d[:n, :n].sum(1)
        return s
    if rule == "coevolving":
        return _apc_mi(prot, L).sum(1)
    if rule == "conserved":
        msa = _load_msa(prot)
        n = min(L, msa.shape[1])
        ent = np.full(L, np.log(len(AA)))
        for j in range(n):
            col = msa[:, j]; col = col[col != GAP]
            if len(col) < 2:
                continue
            f = np.bincount(col, minlength=len(AA)) / len(col)
            f = f[f > 0]
            ent[j] = -(f * np.log(f)).sum()
        return -ent
    if rule == "early":
        root = _paths.cohort("novel", "diffused", "AF3_DIFFUSED_DIR")
        ck = os.environ.get("AF3_ANC_CKPT", "b18")
        e = _read_ca(os.path.join(root, prot, f"{ck}.cif"))
        f_ = _read_ca(os.path.join(root, prot, "CN.cif"))
        n = min(len(e), len(f_))
        dp = np.linalg.norm(e[:n, None] - e[None, :n], axis=-1)
        dr = np.linalg.norm(f_[:n, None] - f_[None, :n], axis=-1)
        out = np.zeros(L)
        for i in range(min(n, L)):
            m = (dr[i] < 15.0) & (np.arange(n) != i)
            if m.sum():
                d = np.abs(dp[i][m] - dr[i][m])
                out[i] = np.mean([(d < t).mean() for t in (0.5, 1.0, 2.0, 4.0)])
        return out
    if rule == "contacts":                 # burial, from the predicted structure
        ca = _model_ca(prot, L)
        D = np.linalg.norm(ca[:, None] - ca[None], axis=-1)
        s = np.zeros(L); n = len(ca); s[:n] = (D < 10.0).sum(1) - 1
        return s
    raise ValueError(rule)


def pair_scores(prot, L, rule, rng):
    """(L,L) score for pair-level selection; only long-range pairs are eligible."""
    ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    sep = np.abs(ii - jj)
    elig = sep >= LONG_SEP
    if rule == "random":
        s = rng.random((L, L))
    elif rule == "coevolving":
        s = _apc_mi(prot, L)
    elif rule == "delta":
        Bm, Bn = _load_B(prot)
        s = np.linalg.norm(Bm - Bn, axis=-1)
    elif rule == "contacts":
        ca = _model_ca(prot, L)
        D = np.linalg.norm(ca[:, None] - ca[None], axis=-1)
        bur = (D < 10.0).sum(1) - 1
        s = np.where(D < CONTACT_THRESH, bur[:, None] + bur[None, :], -np.inf)
    else:                                   # residue rules lifted to pairs
        r = residue_scores(prot, L, rule, rng)
        s = r[:, None] + r[None, :]
    s = 0.5 * (s + s.T)
    s[~elig] = -np.inf
    return s


# ---------------------------------------------------------------- hook
def apply(pair_activations, batch=None):
    """Called from evoformer.py at checkpoint B, during a run with NO MSA."""
    rule = os.environ.get("AF3_ANC_RULE")
    if not rule:
        return pair_activations
    prot = os.environ["AF3_PROTEIN"]
    level = os.environ.get("AF3_ANC_LEVEL", "residue")
    alpha = float(os.environ.get("AF3_ANC_ALPHA", 1.0))
    setid = int(os.environ.get("AF3_ANC_SETID", 0))
    synth = os.environ.get("AF3_ANC_SYNTH", "0") == "1"
    rng = np.random.default_rng(int(os.environ.get("AF3_ANC_SEED", 0)) + 1009 * setid)

    Bm, Bn = _load_B(prot)
    L = Bn.shape[0]
    delta = Bm - Bn

    # count resolution: AF3_ANC_PCT (percent of L) overrides absolute AF3_ANC_N
    # when set, so a fraction scales across protein sizes. Both recorded in the
    # print line so a percent run is traceable to the residue count it used.
    pct_env = os.environ.get("AF3_ANC_PCT", "")
    if pct_env != "":
        pct = float(pct_env)
        n_sel = max(1, int(round(pct / 100.0 * L)))
        count_desc = f"pct={pct}%->n={n_sel}"
    else:
        n_sel = int(os.environ.get("AF3_ANC_N", 10))
        count_desc = f"n={n_sel}"

    ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    sep = np.abs(ii - jj)

    setmode = "single"          # setid==0: the plain top-n selection
    if level == "residue":
        sc = residue_scores(prot, L, rule, rng)
        if setid > 0:
            # DISJOINT sets, so "how many" separates from "which ones". One FIXED
            # permutation of the top-4n pool shared by every setid, then setid k
            # takes slice k. Sets 1-4 are mutually exclusive and jointly cover
            # the pool. (A per-setid rng.choice draws overlap ~25% at n/pool=1/4,
            # and then a shared core could explain every set recovering.)
            pool = np.argsort(sc)[::-1][:max(n_sel * 4, n_sel)]
            perm = np.random.default_rng(
                int(os.environ.get("AF3_ANC_POOL_SEED", 12345))).permutation(pool)
            lo, hi = (setid - 1) * n_sel, setid * n_sel
            if hi <= len(perm):
                sel = np.sort(perm[lo:hi])
                setmode = "disjoint"
            else:
                # Pool too small for this many DISJOINT sets -- happens on short
                # proteins, where L (and hence the ranked pool) is smaller than
                # setid*n. Rather than failing the cell, fall back to sampling
                # n_sel from the pool with a setid-specific rng: the sets are
                # then OVERLAPPING, not disjoint.
                #
                # This is recorded in the [anchor] line and must be honoured in
                # analysis: the "four disjoint sets each recover" claim only
                # holds for cells reported as disjoint. Overlapping sets can
                # share a core, which is exactly the confound disjointness was
                # introduced to remove.
                k = min(n_sel, len(pool))
                sel = np.sort(np.random.default_rng(
                    int(os.environ.get("AF3_ANC_POOL_SEED", 12345)) + 7919 * setid
                ).choice(pool, size=k, replace=False))
                exp_ov = (1.0 - (1.0 - k / float(len(pool))) ) * 100.0
                setmode = (f"OVERLAP(pool={len(pool)} < needed {hi}; "
                           f"~{exp_ov:.0f}% expected shared with any other set)")
        else:
            sel = np.sort(np.argsort(sc)[::-1][:n_sel])
        mask = np.zeros((L, L), bool)
        mask[sel, :] = True
        mask[:, sel] = True
        mask &= (sep >= LONG_SEP)
        desc = f"residues={sel.tolist()[:15]}"
    else:
        sc = pair_scores(prot, L, rule, rng)
        iu = np.triu_indices(L, LONG_SEP)
        vals = sc[iu]
        good = np.isfinite(vals)
        order = np.argsort(np.where(good, vals, -np.inf))[::-1]
        if setid > 0:
            # same disjoint logic at pair level: fixed shuffle, sliced by setid
            pool = order[:max(n_sel * 4, n_sel)]
            perm = np.random.default_rng(
                int(os.environ.get("AF3_ANC_POOL_SEED", 12345))).permutation(pool)
            lo, hi = (setid - 1) * n_sel, setid * n_sel
            if hi <= len(perm):
                take = perm[lo:hi]
                setmode = "disjoint"
            else:
                # same overlap fallback as the residue path; see comment there
                k = min(n_sel, len(pool))
                take = np.random.default_rng(
                    int(os.environ.get("AF3_ANC_POOL_SEED", 12345)) + 7919 * setid
                ).choice(pool, size=k, replace=False)
                setmode = f"OVERLAP(pool={len(pool)} < needed {hi})"
        else:
            take = order[:n_sel]
        mask = np.zeros((L, L), bool)
        mask[iu[0][take], iu[1][take]] = True
        mask |= mask.T
        desc = f"pairs={n_sel}"

    if synth:
        # the shared MSA direction, from this protein's own Delta over eligible
        # pairs: inject a scaled version of it rather than the true values
        c = delta[sep >= LONG_SEP].mean(0)
        c = c / (np.linalg.norm(c) + 1e-8)
        scale = float(np.linalg.norm(delta[sep >= LONG_SEP], axis=-1).mean())
        add = np.zeros_like(delta)
        add[mask] = c * scale
        desc += " SYNTHETIC(c_hat)"
    else:
        add = np.zeros_like(delta)
        add[mask] = delta[mask]

    inc = alpha * add
    live = pair_activations.shape
    pad = np.zeros(live, np.float32)
    k = min(L, live[0])
    pad[:k, :k, :] = inc[:k, :k, :]

    print(f"[anchor] {prot} level={level} rule={rule} {count_desc} alpha={alpha} "
          f"set={setid}[{setmode}] {desc} pairs_set={int(np.triu(mask,1).sum())} "
          f"||add||={float(np.linalg.norm(inc)):.1f}", flush=True)
    return pair_activations + jnp.asarray(pad, dtype=pair_activations.dtype)