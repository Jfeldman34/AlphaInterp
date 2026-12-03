#!/usr/bin/env python3
"""
register_jitter.py -- how wrong can the register be before the transplant stops working?

This is the gate on the whole Foldseek program. Register shifted 3 scores 0.425 against
a 0.442 no-MSA floor, so a globally displaced alignment is worse than no alignment. But
a Foldseek alignment does not fail that way: it is right in most places and off by one
or two residues in some, and it drops some correspondences entirely. Those are different
perturbations and the existing shift/scramble nulls do not measure either.

Three dials, applied to a reference (TM-align / SABmark) register:

  jitter    displace a fraction f of aligned pairs by +/-1 or +/-2 residues along the
            target. Either i.i.d. per pair, or in contiguous runs (--mode block),
            which is how real aligners fail -- a whole strand slips by one, rather
            than scattered single residues.

  dropout   delete a fraction of aligned pairs. Coverage loss alone, which the paper
            shows is survivable and roughly linear across the coverage quartiles. This
            is the control that separates "fewer correspondences" from "wrong ones".

  both      dropout then jitter, to imitate a real Foldseek alignment once
            foldseek_register.py compare has told you its offset distribution.

Outputs AF3 input directories containing the gapped transplant built on the perturbed
register (SI Algorithm 1), ready for run_af3_on_features.py. Score them exactly as the
published transplants and read off where the curve meets the floor.

Suggested first sweep (SABmark, 47 pairs, one direction = 47 runs per condition):
  jitter iid   f = 0.10, 0.25, 0.50 at +/-1
  jitter block f = 0.10, 0.25, 0.50 at +/-1, mean run length 5
  jitter iid   f = 0.25 at +/-2
  dropout      f = 0.10, 0.25, 0.50
Eight conditions, ~376 runs. Add the +/-2 block arm only if +/-1 survives.
"""

import argparse
import copy
import csv
import json
import os
import random
import sys
from collections import defaultdict

GAP = "-"


# --------------------------------------------------------------------------- #
# register I/O (same format as foldseek_register.py)
# --------------------------------------------------------------------------- #

def read_register(path):
    reg = defaultdict(list)
    with open(path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            reg[(row["target"], row["donor"])].append((int(row["i"]), int(row["j"])))
    for k in reg:
        reg[k].sort()
    return dict(reg)


def write_register(path, reg):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["target", "donor", "i", "j"])
        for (t, d), pairs in sorted(reg.items()):
            for i, j in pairs:
                w.writerow([t, d, i, j])


# --------------------------------------------------------------------------- #
# perturbations
# --------------------------------------------------------------------------- #

def dedupe(pairs, length, moved=None, policy="mover"):
    """
    Keep the register one-to-one and inside the chain, and say how much was lost.

    Collisions are the subtle part. On a contiguous register, displacing a pair by
    +1 lands exactly on its neighbour, so a naive "first writer wins" drops roughly
    one pair per jittered pair. The condition then measures coverage loss rather
    than misregistration -- precisely the confound this experiment exists to
    separate. The policy is therefore explicit:

      mover      a displaced pair evicts the incumbent at its destination. The
                 register stays misregistered rather than thinning, which is what
                 a real misalignment looks like.
      incumbent  the undisplaced pair keeps its column and the mover is dropped.

    `moved` is the set of indices into `pairs` that were displaced; it decides who
    counts as a mover. Returns (pairs, n_lost).
    """
    moved = moved or set()
    n_in = len(pairs)

    # Order the writers so the winner lands first, then take first-wins. With
    # policy "mover", movers are written before incumbents.
    def rank(item):
        m, (i, j) = item
        is_mover = m in moved
        pref = 0 if (is_mover == (policy == "mover")) else 1
        return (pref, i, j)

    seen_i, seen_j, out = set(), set(), []
    for _, (i, j) in sorted(enumerate(pairs), key=rank):
        if i < 0 or (length is not None and i >= length):
            continue
        if i in seen_i or j in seen_j:
            continue
        seen_i.add(i)
        seen_j.add(j)
        out.append((i, j))
    out.sort()
    return out, n_in - len(out)


def jitter_iid(pairs, frac, offsets, rng, length, policy="mover"):
    n = len(pairs)
    k = int(round(frac * n))
    idx = set(rng.sample(range(n), k)) if k else set()
    out = []
    for m, (i, j) in enumerate(pairs):
        out.append((i + rng.choice(offsets), j) if m in idx else (i, j))
    kept, lost = dedupe(out, length, moved=idx, policy=policy)
    return kept, k, lost


def jitter_block(pairs, frac, offsets, rng, length, mean_run, policy="mover"):
    """
    Displace contiguous runs. Runs are drawn until the requested fraction of pairs is
    covered; each run takes one offset, so adjacency is preserved inside it. This is
    the realistic failure: an aligner slips a secondary-structure element by one.
    Only the run boundaries collide, so coverage survives far better than under iid.
    """
    n = len(pairs)
    target_k = int(round(frac * n))
    moved = set()
    shifts = {}
    guard = 0
    while len(moved) < target_k and guard < 10000:
        guard += 1
        run_len = max(1, int(rng.expovariate(1.0 / mean_run)))
        start = rng.randrange(n)
        off = rng.choice(offsets)
        for m in range(start, min(start + run_len, n)):
            if m not in moved:
                moved.add(m)
                shifts[m] = off
            if len(moved) >= target_k:
                break
    out = []
    for m, (i, j) in enumerate(pairs):
        out.append((i + shifts.get(m, 0), j))
    kept, lost = dedupe(out, length, moved=moved, policy=policy)
    return kept, len(moved), lost


def dropout(pairs, frac, rng):
    n = len(pairs)
    k = int(round(frac * n))
    if k <= 0:
        return list(pairs), 0
    drop = set(rng.sample(range(n), k))
    return [p for m, p in enumerate(pairs) if m not in drop], k


# --------------------------------------------------------------------------- #
# gapped transplant (SI Algorithm 1)
# --------------------------------------------------------------------------- #

def parse_a3m(text):
    """Returns [(header, sequence)]."""
    out, hdr, cur = [], None, []
    for ln in text.splitlines():
        if ln.startswith(">"):
            if hdr is not None:
                out.append((hdr, "".join(cur)))
            hdr, cur = ln, []
        elif ln:
            cur.append(ln)
    if hdr is not None:
        out.append((hdr, "".join(cur)))
    return out


def match_states(seq):
    """A3M: uppercase and '-' are match states, lowercase are insertions (dropped)."""
    return [c for c in seq if c.isupper() or c == GAP]


def gapped_transplant(donor_rows, alignment, target_len, min_residues=10):
    """
    For each donor row s: allocate L_A gaps, then r[i] <- s[j] for every (i,j).
    Rows retaining fewer than min_residues are discarded.
    """
    out = []
    for hdr, seq in donor_rows:
        s = match_states(seq)
        r = [GAP] * target_len
        kept = 0
        for i, j in alignment:
            if 0 <= i < target_len and 0 <= j < len(s):
                c = s[j]
                r[i] = c
                if c != GAP:
                    kept += 1
        if kept >= min_residues:
            out.append((hdr, "".join(r)))
    return out


def build_input(target_json, donor_json, alignment, out_json, name):
    with open(target_json) as fh:
        tgt = json.load(fh)
    with open(donor_json) as fh:
        dnr = json.load(fh)

    tprot = tgt["sequences"][0]["protein"]
    query = tprot["sequence"]
    L = len(query)

    donor_rows = parse_a3m(dnr["sequences"][0]["protein"].get("unpairedMsa") or "")
    if donor_rows:
        donor_rows = donor_rows[1:]  # drop the donor's own query row

    rows = gapped_transplant(donor_rows, alignment, L)

    # The target's own query is row 1 of every condition, unchanged.
    a3m = [f">query\n{query}"]
    for hdr, seq in rows:
        a3m.append(f"{hdr}\n{seq}")

    new = copy.deepcopy(tgt)
    prot = new["sequences"][0]["protein"]
    prot["unpairedMsa"] = "\n".join(a3m) + "\n"
    prot["pairedMsa"] = ""          # empty throughout, including controls
    prot["templates"] = []
    new["name"] = name

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(new, fh)
    return len(rows), L


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", required=True,
                    help="reference register TSV (target, donor, i, j)")
    ap.add_argument("--json-glob", required=True,
                    help="AF3 input template, e.g. "
                         "'Sabmark_More_Intermediates/.../{id}/{id}_data.json'")
    ap.add_argument("--out", required=True, help="output feature directory")
    ap.add_argument("--mode", choices=["iid", "block", "dropout", "none"],
                    default="iid")
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--offsets", default="1",
                    help="displacement magnitudes, e.g. '1' for +/-1 or '1,2' for "
                         "+/-1 and +/-2. Signed values are taken literally and used "
                         "as given, for an asymmetric jitter; note that a leading "
                         "minus needs '--offsets=-1,1'.")
    ap.add_argument("--collision", choices=["mover", "incumbent"], default="mover",
                    help="who keeps a column when a displaced pair lands on an "
                         "occupied one. 'mover' keeps the register misregistered "
                         "rather than thinning it, and is what you want.")
    ap.add_argument("--coverage-control", default=None,
                    help="also write, to this directory, a dropout-only transplant "
                         "matched per target to the final coverage of the jittered "
                         "one. This is the control that separates misregistration "
                         "from the coverage the jitter costs.")
    ap.add_argument("--mean-run", type=float, default=5.0,
                    help="mean run length for --mode block")
    ap.add_argument("--dropout-first", type=float, default=0.0,
                    help="drop this fraction before jittering, to imitate a real "
                         "aligner that both misses and misplaces")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None,
                    help="condition name; defaults to mode+frac")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    raw_offsets = [int(x) for x in args.offsets.split(",") if x.strip()]
    if all(o > 0 for o in raw_offsets):
        offsets = sorted({s * o for o in raw_offsets for s in (-1, 1)})
    else:
        offsets = raw_offsets
    tag = args.tag or f"{args.mode}{int(round(args.frac*100)):02d}"
    rng = random.Random(args.seed)

    reg = read_register(args.register)
    stats = []
    out_reg = {}
    ctrl_reg = {}

    for (t, d), pairs in sorted(reg.items()):
        tj = args.json_glob.format(id=t)
        dj = args.json_glob.format(id=d)
        if not (os.path.exists(tj) and os.path.exists(dj)):
            print(f"skip {t}/{d}: missing input json", file=sys.stderr)
            continue

        with open(tj) as fh:
            L = len(json.load(fh)["sequences"][0]["protein"]["sequence"])

        work = list(pairs)
        n_dropped = 0
        if args.dropout_first > 0:
            work, n_dropped = dropout(work, args.dropout_first, rng)

        n_lost = 0
        if args.mode == "iid":
            work, n_moved, n_lost = jitter_iid(work, args.frac, offsets, rng, L,
                                               args.collision)
        elif args.mode == "block":
            work, n_moved, n_lost = jitter_block(work, args.frac, offsets, rng, L,
                                                 args.mean_run, args.collision)
        elif args.mode == "dropout":
            work, extra = dropout(work, args.frac, rng)
            n_dropped += extra
            n_moved = 0
        else:
            work, n_lost = dedupe(work, L)
            n_moved = 0

        name = f"{t}__{d}__{tag}"
        out_json = os.path.join(args.out, name, f"{name}_data.json")
        out_reg[(t, d)] = work

        if args.dry_run:
            n_rows = -1
        else:
            n_rows, L = build_input(tj, dj, work, out_json, name)

        # Coverage-matched control: the reference register thinned at random to the
        # same number of pairs, so the only difference from the jittered condition
        # is that the surviving correspondences are correct.
        n_ctrl_rows = None
        if args.coverage_control:
            keep = len(work)
            ctrl = sorted(rng.sample(pairs, keep)) if keep <= len(pairs) else list(pairs)
            cname = f"{t}__{d}__{tag}_covctl"
            ctrl_reg[(t, d)] = ctrl
            if not args.dry_run:
                n_ctrl_rows, _ = build_input(
                    tj, dj, ctrl,
                    os.path.join(args.coverage_control, cname, f"{cname}_data.json"),
                    cname)

        exact = len(set(pairs) & set(work))
        stats.append(dict(
            target=t, donor=d, condition=tag, name=name,
            target_len=L,
            n_ref_pairs=len(pairs), n_final_pairs=len(work),
            requested_frac=args.frac,
            n_requested_moved=n_moved, n_dropped=n_dropped,
            n_lost_to_collision=n_lost,
            realized_exact=exact,
            realized_frac_perturbed=1 - exact / len(pairs) if pairs else 0.0,
            realized_frac_misregistered=(
                (len(work) - exact) / len(work) if work else 0.0),
            coverage=len(work) / L if L else 0.0,
            coverage_ref=len(pairs) / L if L else 0.0,
            msa_rows=n_rows,
            control_msa_rows=n_ctrl_rows,
        ))

    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, f"register_jitter_stats_{tag}.csv")
    with open(sp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)
    write_register(os.path.join(args.out, f"register_{tag}.tsv"), out_reg)
    if args.coverage_control:
        os.makedirs(args.coverage_control, exist_ok=True)
        write_register(
            os.path.join(args.coverage_control, f"register_{tag}_covctl.tsv"),
            ctrl_reg)

    def med(field):
        v = sorted(s[field] for s in stats)
        return v[len(v) // 2] if v else 0.0

    print(f"\ncondition {tag}: {len(stats)} transplants", file=sys.stderr)
    if stats:
        print(f"  median misregistered fraction  {med('realized_frac_misregistered'):.3f}"
              f"  (requested {args.frac})", file=sys.stderr)
        print(f"  median coverage                {med('coverage'):.3f}"
              f"  (reference {med('coverage_ref'):.3f})", file=sys.stderr)
        print(f"  median pairs lost to collision {med('n_lost_to_collision'):.0f}",
              file=sys.stderr)
    print(f"  stats -> {sp}", file=sys.stderr)
    if args.coverage_control:
        print(f"  coverage-matched control -> {args.coverage_control}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
