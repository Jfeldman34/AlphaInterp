<p align="center">
  <img src="assets/alphainterp.png" alt="AlphaInterp" width="260">
</p>

# AlphaInterp

Work on how AlphaFold 3 turns an alignment of related sequences into a
structure, and on using that to fold proteins it would otherwise get wrong.

## The papers

| | |
|---|---|
| **AlphaInterp: Revealing how AlphaFold 3 processes structure, confidence, and evolutionary information**<br>Jonathan Feldman, Jeffrey Skolnick<br>*PLOS Computational Biology*, November 19, 2026 | [doi:10.1371/journal.pcbi.1014981](https://doi.org/10.1371/journal.pcbi.1014981) |
| **A Shortcut to Structure in AlphaFold 3**<br>Jonathan Feldman, Jeffrey Skolnick<br>arXiv | [arXiv:2610.08937](https://arxiv.org/abs/2610.08937) |
| **Borrowing Structure: Transplanting MSA-Encoded Structural Information in AlphaFold 3**<br>Jonathan Feldman, Jeffrey Skolnick<br>Forthcoming | |

The code is for the second and third papers. The first adds no code beyond
what is here.

## What is in this repository

| | |
|---|---|
| `third_party/alphafold3/` | AlphaFold 3, upstream, plus the modifications the work needs. The first commit is unmodified upstream and the second is the instrumentation, so the difference between them is exactly what was changed. `third_party/README.md` says why. |
| `papers/shortcut/` | *A Shortcut to Structure in AlphaFold 3*: the interventions on the model's internal representations |
| `papers/borrowing/` | *Borrowing Structure*: the transplant method, as the experiments and as an installable tool |
| `utils/` | alignment generation and the input preparation the papers share |
| `configs/` | every path and setting, so none are in the code |

Code only. The derived data (representations, predicted structures, score
tables) is not here.

## Using the method

The installable tool is `papers/borrowing/tool`. It takes a protein, finds a
structurally similar donor in a structure database, and writes the donor's
alignment onto the protein so AlphaFold 3 can fold it with that alignment as its
only evidence. One or two donors, from whichever databases you choose.

```
pip install -e papers/borrowing/tool
borrow --help
```

`papers/borrowing/README.md` has the details.

## Configuration

No path appears in any script. Two config files hold them, each with a tracked
`.example.yaml` to copy:

```
cp configs/alphafold.example.yaml configs/alphafold.yaml
cp configs/shortcut.example.yaml  configs/shortcut.yaml
```

`alphafold.yaml` holds the model, the databases and the AlphaFold 3 checkout.
`shortcut.yaml` holds the Shortcut paper's inputs and outputs. The real files
are gitignored; the examples are not. The tool keeps its own settings in
`~/.borrow/config.yaml`, since it is installed and used on its own.

## Requirements

AlphaFold 3 and its weights are not distributed here, and running them is
subject to DeepMind's terms. The borrowing work also needs Foldseek and ProstT5;
the tool can download the structure databases itself.
