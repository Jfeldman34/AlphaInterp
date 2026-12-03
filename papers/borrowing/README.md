# Borrowing Structure

Transplanting MSA-encoded structural information in AlphaFold 3.

AlphaFold 3 reads structure out of a multiple sequence alignment. That reading
is transferable: the alignment of a protein that shares a target's fold, but
not its sequence, can be written onto the target through the two proteins'
structural correspondence, and the model recovers much of the accuracy it would
have reached from an alignment of its own.

Two things are here. `tool/` is the method packaged so it can be installed and
run on a new protein. `code/` is the code the experiments were run with.

## tool/

```
pip install -e tool
borrow --help
```

An installable orchestrator: search a structure database for a donor, apply the
admissibility filters, build the register, transplant, and optionally fold. One
or two donors, from whichever databases the caller chooses. Its own README
covers setup and use.

The tool does not reimplement retrieval. It calls `foldseek_register.py`, which
ships inside it at `tool/src/borrow/scripts/`, so the search and the register
are the same implementation the results came from. That is also why `code/`
below does not carry a second copy of that file.

Regenerating the paper's two-donor inputs with the tool reproduces them byte
for byte, alignment rows included.

## code/

| script | what it does |
|---|---|
| `foldseek_register.py` | the search and the register: builds the Foldseek command, applies the admissibility filters, walks the aligned strings into residue pairs, and reports the retrieval funnel including the rejections. Lives in `tool/src/borrow/scripts/`. |
| `multi_donor_transplant.py` | transplants two donors onto one target, in `stack` or `partition` mode |
| `predict_3di.py` | ProstT5 sequence-to-3Di prediction, scored against Foldseek's own 3Di from the experimental structure |
| `build_ref_register.py` | the reference register, built from the experimental structures rather than from a search, which bounds what a perfect retrieval could achieve |
| `register_jitter.py` | shifts a register by a fixed number of residues, the ablation showing a misaligned register is worse than no alignment at all |
| `score_cohort.py` | TM-scores predictions against their experimental structures and assembles the per-condition tables |

A single-donor transplant is `borrow transplant --register` with no second
register, or `transplant/msa_transplant_setup.py` on the shortcut side, which
is what the paper used.

The scripts that turned these outputs into the tables and figures are not
included.

## What a donor has to satisfy

A donor is admissible only if it is structurally close to the target and
sequentially unrelated to it, so the target's own homology search could not
have found it:

| | |
|---|---|
| alignment TM-score | at least 0.5 |
| sequence identity | at most 0.195 |
| aligned residues | at least 30 |
| donor alignment depth | at least 100 rows |
| sequences shared between the two alignments | none |

These are the defaults in the tool, so a plain run applies the published
filter.

## The limitation worth stating

The rows that get transplanted are the *donor's* alignment, so it has to exist
already. Producing one from scratch means running AlphaFold 3's data pipeline
against UniRef90, MGnify and BFD. For donors drawn from a well-studied set a
precomputed alignment store is the cheaper route, and the tool accepts either.
