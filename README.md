<p align="center">
  <img src="assets/alphainterp.png" alt="AlphaInterp" width="600">
</p>

<h1 align="center">AlphaInterp</h1>

<p align="center"><em>What AlphaFold 3 learns from a multiple sequence alignment, and how that information can be borrowed.</em></p>

---

## Motivation

AlphaFold 3 predicts a protein's structure from its sequence and a multiple
sequence alignment (MSA) of related proteins. Remove the alignment, and the
model often fails to recover the global fold, even after ten recycling steps.
What, then, does the alignment provide that the sequence alone does not?

The conventional explanation emphasizes evolutionary relationships:
correlated changes across sequences reveal which residues may interact.
Our work suggests that AlphaFold 3 extracts something more direct—a
representation of structural organization. Crucially, that information need
not come from the target protein's own evolutionary history. It can be
borrowed from another protein, even one with little sequence similarity.

This repository brings together three papers examining how AlphaFold 3
processes that information, how it shapes the predicted structure, and how
we can transfer it between proteins.

## Three Papers, One Research Direction

### 1. AlphaInterp: Revealing how AlphaFold 3 processes structure, confidence, and evolutionary information

Jonathan Feldman, Jeffrey Skolnick. *PLOS Computational Biology*,
19 November 2026.
[doi:10.1371/journal.pcbi.1014981](https://doi.org/10.1371/journal.pcbi.1014981)

We examine where structural information emerges within AlphaFold 3, what its
confidence measures reflect, and how evolutionary information contributes
to its internal representations. This work establishes the foundation for
the interventions explored in the following two papers.

### 2. A Shortcut to Structure in AlphaFold 3

Jonathan Feldman, Jeffrey Skolnick.
[arXiv:2610.08937](https://arxiv.org/abs/2610.08937)

We find that the global fold becomes recoverable within the early Pairformer
blocks. By intervening on the pair representation, residue by residue, we
identify which components of the MSA-derived information determine that fold.

We then ask whether this information must come from the target's own MSA.
Using a known structural alignment, we transfer information from a
structurally similar but sequence-dissimilar donor protein and recover much
of the accuracy obtained with the target's own alignment. This establishes
that structural information can be transferred, but leaves an important
practical question: can we do so without knowing the target's structure?

### 3. Borrowing Structure: Transplanting MSA-Encoded Structural Information in AlphaFold 3

Jonathan Feldman, Jennifer Luo, Jeffrey Skolnick. Forthcoming.

We extend this approach to proteins whose structures are unknown. ProstT5
predicts a 3Di structural alphabet sequence from the target's amino acid
sequence. Foldseek then searches a structure database for suitable donors,
and the resulting alignment determines how the donor's MSA is mapped onto
the target.

Across 351 proteins deposited after the training cutoff, each representing
a distinct fold, 330 had a donor with no more than 20% sequence identity.
Median TM-scores against experimental structures were:

| Input | Median TM-score |
|---|---:|
| No MSA | 0.370 |
| One donor's MSA | 0.580 |
| Two donors' MSAs | 0.708 |
| Target's own MSA | 0.871 |

The improvement depends primarily on how much structural organization the
donor shares with the target.

## Repository Contents

This repository contains the code for these studies. Derived data,
including internal representations, predicted structures, and score
tables, are not included.

| Directory | Contents |
|---|---|
| `third_party/alphafold3/` | AlphaFold 3 source code with the modifications used in this work. The first commit contains unmodified upstream code; the second adds our instrumentation, making the changes directly inspectable. See `third_party/README.md` for details. |
| `papers/shortcut/` | Experiments intervening on the model's internal representations. |
| `papers/borrowing/` | MSA transplantation experiments and an installable tool for applying the method to new proteins. |
| `utils/` | Shared utilities for alignment generation and input preparation. |
| `configs/` | Configuration files for paths and experiment settings. |

The first paper requires no additional code beyond what is included here.

## Applying the Method to a New Protein

The tool in `papers/borrowing/tool` takes a protein sequence, searches a
structure database for donors, maps their alignments onto the target, and
passes the resulting input to AlphaFold 3. It supports one or two donors
and allows you to choose which databases to search.

Install the tool and view its available options:

```bash
pip install -e papers/borrowing/tool
borrow --help
