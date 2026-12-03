<p align="center">
  <img src="assets/alphainterp.png" alt="AlphaInterp" width="600">
</p>

<h1 align="center">AlphaInterp</h1>

<p align="center"><em>Opening the black box of AlphaFold 3, then using what we find inside it.</em></p>

---

## Why this exists

AlphaFold 3 is one of the most consequential tools biology has ever had. Give it
a sequence and it hands back a structure, and a great deal of modern science now
leans on that answer: drug discovery, protein design, the study of disease, and
the screening of proteins nobody has ever seen before.

Almost none of that science can explain *why* the answer is what it is.

The model is enormous, and it speaks in numbers that mean nothing to a person.
When it is right, we do not know what it was relying on. When it is wrong, we
usually cannot tell, and neither can the model. A confidence score is only a
number the model has produced about its own work. That is a fragile thing to
build on, and it is getting more fragile as these models spread into places
where a wrong structure has real costs.

You cannot trust what you cannot inspect. You cannot make a system safer if you
do not know what it depends on. And you cannot predict where it will fail until
you have looked at how it works.

This project is that look.

## What we found, and what we did with it

We started by asking the plainest question: when AlphaFold 3 folds a protein,
where does the information come from? The answer turned out to run through one
place in particular, the alignment of related sequences the model reads before
it does anything else. That alignment carries a description of structure, the
model reads it early, and it can be taken apart, moved, and put back.

Three papers follow from that.

### 1. AlphaInterp

**Revealing how AlphaFold 3 processes structure, confidence, and evolutionary information**<br>
Jonathan Feldman, Jeffrey Skolnick. *PLOS Computational Biology*, November 19, 2026.<br>
[doi:10.1371/journal.pcbi.1014981](https://doi.org/10.1371/journal.pcbi.1014981)

The foundation. How the model represents structure, how it arrives at its
confidence, and what it takes from evolutionary information, laid out so that a
person can follow it.

### 2. A Shortcut to Structure in AlphaFold 3

Jonathan Feldman, Jeffrey Skolnick. arXiv.<br>
[arXiv:2610.08937](https://arxiv.org/abs/2610.08937)

Having found where the structural information enters, we reached inside the
model, replaced what it had written, and watched what changed. This is the
paper that shows the alignment is not just background evidence. It is a route
to the fold.

### 3. Borrowing Structure

**Transplanting MSA-Encoded Structural Information in AlphaFold 3**<br>
Jonathan Feldman, Jennifer Luo, Jeffrey Skolnick. (Forthcoming)

The first two papers proved that this exists. This one makes it useful. If the
alignment carries structure, then a protein that has no good alignment of its
own can borrow one from a different protein that folds the same way, even one
with no sequence in common. We built it into a tool that anyone can install.

## Why it matters for safety

A model that is understood is a model that can be checked. Knowing what
AlphaFold 3 depends on tells you when its answer deserves trust and when it is
guessing. It tells you what a confidence score is actually measuring. It tells
you how the model behaves on proteins unlike anything it has seen, which is
exactly where the stakes are highest and the evidence is thinnest. And it tells
you how easily its behavior can be steered, which is something anyone relying on
these predictions, or defending against their misuse, needs to know.

Biology is going to be built on models like this one. We would like to know how
they work before it is.

---

## What is in this repository

| | |
|---|---|
| `third_party/alphafold3/` | AlphaFold 3, upstream, plus the modifications the work needs. The first commit is unmodified upstream and the second is the instrumentation, so the difference between them is exactly what was changed. `third_party/README.md` says why. |
| `papers/shortcut/` | *A Shortcut to Structure in AlphaFold 3*: the interventions on the model's internal representations |
| `papers/borrowing/` | *Borrowing Structure*: the transplant method, as the experiments and as an installable tool |
| `utils/` | alignment generation and the input preparation the papers share |
| `configs/` | every path and setting, so none are in the code |

The code is for the second and third papers. The first adds no code beyond what
is here. Code only: the derived data (representations, predicted structures,
score tables) is not included.

## Using the method

The installable tool is `papers/borrowing/tool`. Give it a protein and it finds a
structurally similar donor in a structure database, then writes the donor's
alignment onto the protein so AlphaFold 3 can fold it with that alignment as its
only evidence. One donor or two, from whichever databases you choose.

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

`environment.yml` is the conda environment the work was run in:

```
conda env create -f environment.yml
conda activate alphainterp
```

AlphaFold 3 and its weights are not distributed here, and running them is
subject to DeepMind's terms. The borrowing work also needs Foldseek and ProstT5;
the tool can download the structure databases itself.
