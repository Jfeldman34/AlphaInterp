# scripts

The retrieval and register code the papers ran, shipped unchanged so the tool
calls the same implementation the results came from rather than a second copy of
the same logic.

`foldseek_register.py`
: builds the Foldseek command, applies the admissibility filters, walks the
  aligned strings into residue pairs, and writes the register. `borrow search`
  and `borrow run` invoke its `search` subcommand.

If this file is the only thing in the directory, the copy step was missed:

    cp papers/borrowing/code/foldseek_register.py src/borrow/scripts/
