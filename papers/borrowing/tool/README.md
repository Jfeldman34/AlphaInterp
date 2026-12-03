# borrow

Fold a protein using a structurally similar protein's alignment.

AlphaFold 3 reads a multiple sequence alignment, not a structure. If a protein
has no usable alignment of its own, the information it is missing can be taken
from a different protein that happens to fold the same way: find such a protein,
align the two structurally, write the donor's alignment rows onto the target's
columns through that alignment, and fold the result. The donor need not be a
homolog, and in the experiments it deliberately was not.

This package is the method as a tool. It is not a reproduction script for the
papers; the analysis code for those is in `papers/`.

## What a run does

1. **Search.** The target is searched against a structure database with
   Foldseek. From a sequence alone, ProstT5 predicts the 3Di string first, so no
   structure of the target is needed. From a structure, the coordinates are used.
2. **Filter.** A donor is kept only if it is structurally close to the target
   (TM-score at least 0.5 over at least 30 residues) and sequentially unrelated
   to it (identity at most 0.195, no shared alignment rows), and only if its own
   alignment is at least 100 rows deep. The rejections are printed with the
   accepted donors, because counting only the successes would flatter every
   number that follows.
3. **Transplant.** Each row of the donor's alignment becomes a row of the
   target's, with every donor residue placed at the target column the structural
   alignment pairs it to. Everything else is a gap. The target's own sequence is
   row one, the paired alignment is empty, and templates are off, so the
   structural information reaches the model only through the alignment.
4. **Fold**, optionally, with AlphaFold 3: one seed, one diffusion sample, and
   the data pipeline skipped, since the input already carries its alignment.

With two databases, two donors are transplanted at once. `stack` lets both
donors write a column they both claim; `partition` gives contested columns to
the first donor and lets the second fill only what the first leaves empty.

## Install

```
pip install .
```

Needs `foldseek` on PATH. AlphaFold 3 and its weights are not included;
installing and running them is subject to DeepMind's terms.

## Setup

```
borrow init                                     # writes ~/.borrow/config.yaml
foldseek databases ProstT5 ~/prostt5 tmp        # needed for sequence queries
borrow db download swissprot --to ~/foldseek    # AlphaFold DB, Swiss-Prot
borrow db download bfvd --to ~/foldseek         # viral structures
borrow db list
```

Any Foldseek database works. One built yourself is registered with
`borrow db add <name> <prefix>`, where the prefix is the same string you would
pass to `foldseek search`.

## Use

One donor:

```
borrow run targets.fasta --db swissprot --out run1 \
    --donor-msa-dir /path/to/donor_a3m
```

Two donors, one database each:

```
borrow run targets.fasta --db swissprot --db2 bfvd --out run2 \
    --donor-msa-dir /path/to/donor_a3m --mode stack
```

Then fold:

```
borrow run targets.fasta --db swissprot --out run1 \
    --donor-msa-dir /path/to/donor_a3m \
    --fold --af3-dir /path/to/alphafold3 --model-dir /path/to/af3_params
```

The steps also run separately, so a search can be inspected before anything is
built: `borrow search`, then `borrow transplant --register ...`.

## The donor's alignment

The transplanted rows are the **donor's** alignment, so it has to exist already.
There are two ways to supply it:

- `--donor-msa-dir DIR` — a directory of `<donor id>.a3m` files.
- `--donor-json-glob 'dir/{id}/{id}_data.json'` — AlphaFold 3 data-pipeline
  output, read from its `unpairedMsa`.

Generating one from scratch means running AF3's data pipeline against UniRef90,
MGnify and BFD, which is a large download. For donors drawn from Swiss-Prot or
another well-studied set, a precomputed alignment store is usually the cheaper
route.

## Settings

Every threshold is a flag and every flag has the paper's value as its default,
so a plain run reproduces the published filter. `~/.borrow/config.yaml` holds
whatever should not be retyped: the ProstT5 directory, the AF3 checkout, the
donor alignment location.

| | default | |
|---|---|---|
| `--min-tm` | 0.5 | donor must fold like the target |
| `--max-identity` | 0.195 | donor must not be findable by sequence |
| `--min-aligned` | 30 | register pairs worth transplanting |
| `--min-donor-depth` | 100 | donor must have something to lend |
| `--max-shared` | 0 | sequences the two alignments may share |
| `--alignment-type` | 2 | Foldseek 3Di + amino acid |
| `--evalue` | 10.0 | |
| `--max-seqs` | 1000 | |

## Caveats

The register is the method. A donor aligned a few residues out of frame is
worse than no alignment at all, so the structural alignment, not the choice of
donor, is what a failed run usually comes down to.

Which databases the two donors come from is entirely the caller's choice, as is
whether there is a second donor at all. `--db2` may be a different database
(what the experiments did: a general one and a viral one), the same database, or
absent. One search keeps the best admissible donor per target, so when both
searches hit the same database a target often gets the same donor twice; those
targets are transplanted from one donor and named in the run's output rather
than silently counted as two.

The same holds for the alignments: `--donor2-msa-dir` and `--donor2-json-glob`
exist for when donor 2's alignments live somewhere else, and fall back to donor
1's when they do not.
