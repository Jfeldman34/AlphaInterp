<p align="center">
  <img src="assets/alphainterp.png" alt="AlphaInterp" width="600">
</p>

<h1 align="center">AlphaInterp</h1>

<p align="center"><em>What AlphaFold 3 reads from a multiple sequence alignment, and how to borrow it.</em></p>

---

## Motivation

AlphaFold 3 is given a sequence and an alignment of that sequence's relatives,
and returns a structure. Remove the alignment and the model often cannot
determine the fold at all, even after a full forward pass and ten recycling
steps. So the alignment is carrying something the sequence alone does not.

The usual answer is that it carries evolutionary history: which positions vary
together, read as contacts. We find that what the model reads is more direct
than that. It reads a description of the structure, and that description is not
tied to the query's own ancestry. It can be taken from a different protein
entirely.

## Exploration in Three Papers

**1. AlphaInterp: Revealing how AlphaFold 3 processes structure, confidence, and
evolutionary information.** Jonathan Feldman, Jeffrey Skolnick. *PLOS
Computational Biology*, 19 November 2026.
[doi:10.1371/journal.pcbi.1014981](https://doi.org/10.1371/journal.pcbi.1014981)

Where structure appears inside the model, what the confidence measures track,
and what the alignment contributes.

**2. A Shortcut to Structure in AlphaFold 3.** Jonathan Feldman, Jeffrey
Skolnick. [arXiv:2610.08937](https://arxiv.org/abs/2610.08937)

The alignment is read early: the model resolves the global fold within the first
few Pairformer blocks. Replacing the pair representation at that point, residue
by residue, shows which part of what the MSA module writes determines the
structure. The alignment of a structurally similar but sequence-dissimilar
protein, transplanted onto a target through their structural alignment, recovers
much of the accuracy the target reaches with its own.

**3. Borrowing Structure: Transplanting MSA-Encoded Structural Information in
AlphaFold 3.** Jonathan Feldman, Jennifer Luo, Jeffrey Skolnick. Forthcoming.

The transplant done without any knowledge of the target's structure. ProstT5
predicts the target's 3Di string from sequence, Foldseek searches that against a
structure database, and the register comes from the resulting alignment. Across
351 proteins deposited after the training cutoff, each a distinct fold, 330
found a donor at or below 20% sequence identity. Median TM-score against
experiment: 0.370 with no alignment, 0.580 with the donor's, 0.708 with two
donors, 0.871 with the protein's own. The benefit tracks how much fold the donor
shares and little else.

## What This Repo Contains

Code only. The derived data --- representations, predicted structures, score
tables --- is not included.

| | |
|---|---|
| `third_party/alphafold3/` | AlphaFold 3, upstream, plus the modifications the work needs. The first commit is unmodified upstream and the second is the instrumentation, so the difference between them is exactly what changed. `third_party/README.md` says why. |
| `papers/shortcut/` | the interventions on the model's internal representations |
| `papers/borrowing/` | the transplant: the experiments, and the method as an installable tool |
| `utils/` | alignment generation and input preparation, shared |
| `configs/` | every path and setting, so none are in the code |

The first paper adds no code beyond what is here.

## Tooling

`papers/borrowing/tool` is the method packaged to run on a new protein. Give it
a sequence; it searches a structure database for a donor, builds the register,
transplants the donor's alignment, and hands the result to AlphaFold 3. One
donor or two, from whichever databases you choose.

```
pip install -e papers/borrowing/tool
borrow --help
```

Every threshold is a flag and defaults to the value the paper used.
`papers/borrowing/README.md` has the details.

## Configuration

No path appears in any script. Two config files hold them, each with a tracked
`.example.yaml` to copy:

```
cp configs/alphafold.example.yaml configs/alphafold.yaml
cp configs/shortcut.example.yaml  configs/shortcut.yaml
```

`alphafold.yaml` holds the model, the databases and the AlphaFold 3 checkout.
`shortcut.yaml` holds that paper's inputs and outputs. The real files are
gitignored; the examples are not. The tool keeps its own settings in
`~/.borrow/config.yaml`, since it is installed and used on its own.

## Requirements

```
conda env create -f environment.yml
conda activate alphainterp
```

AlphaFold 3 and its weights are not distributed here, and running them is
subject to DeepMind's terms. The borrowing work also needs Foldseek and ProstT5;
the tool can download the structure databases itself.
