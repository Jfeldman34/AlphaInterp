"""Fold a protein using a structurally similar donor's alignment.

AlphaFold 3 reads a description of structure from a multiple sequence
alignment, not only the query's evolutionary history. That description is
transferable: the alignment of a protein that shares the target's fold, but
not its sequence, can be written onto the target and recovers much of the
accuracy the target reaches with an alignment of its own.

This package does that end to end. Given a sequence it predicts the target's
3Di string, searches a structure database for a donor, reads the
residue-to-residue register out of the alignment, rewrites the donor's
alignment onto the target's columns, and hands the result to AlphaFold 3.
"""
__version__ = "0.1.0"
