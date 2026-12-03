# AlphaInterp

Code for two papers on how AlphaFold 3 uses a multiple sequence alignment.

The first asks what the alignment contributes and where in the model it is
read. The second takes the answer and uses it: if the alignment carries a
description of structure, that description can be taken from a different
protein with the same fold.

Code only. The derived data — representations, predicted structures, score
tables — is not in this repository.

## Layout

| | |
|---|---|
| `third_party/alphafold3/` | AlphaFold 3, upstream, plus the modifications the work needs. The first commit is unmodified upstream, the second is the instrumentation, so the diff between them is exactly what was changed. `third_party/README.md` says why. |
| `papers/shortcut/` | A Shortcut to Structure in AlphaFold 3 — the interventions on the model's internal representations |
| `papers/borrowing/` | Borrowing Structure — the transplant method, as experiments and as an installable tool |
| `utils/` | alignment generation and the input preparation both papers use |
| `configs/` | every path and setting, so none are in the code |

## Configuration

No path appears in any script. Two config files hold them, each with a tracked
`.example.yaml` to copy:

```
cp configs/alphafold.example.yaml configs/alphafold.yaml
cp configs/shortcut.example.yaml  configs/shortcut.yaml
```

`alphafold.yaml` is the model, the databases and the AlphaFold 3 checkout.
`shortcut.yaml` is where that paper's inputs and outputs live. The real files
are gitignored; the examples are not.

`papers/borrowing/tool` keeps its own settings in `~/.borrow/config.yaml`,
since it is installed and used independently of this repository.

## Requirements

AlphaFold 3 and its weights are not distributed here, and running them is
subject to DeepMind's terms. Foldseek and ProstT5 are needed for the borrowing
work; the tool can download the structure databases itself.
