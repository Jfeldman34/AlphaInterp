#!/usr/bin/env python3
"""
predict_3di.py -- predict Foldseek 3Di strings from amino-acid sequence with ProstT5.

Replaces `foldseek createdb --prostt5-model`, which in the static/conda builds accepts
the flag and then silently writes an amino-acid-only database (no _ss sub-database) when
its bundled inference is unavailable.

Two outputs:
  <out>.3di.fasta   predicted 3Di, UPPERCASE (the case Foldseek's _ss database wants)
  <out>.aa.fasta    the amino-acid sequences, same ids and order

Notes that cost time if you rediscover them:
  * The tokenizer must be loaded as T5Tokenizer with use_fast=False. AutoTokenizer tries
    to convert the SentencePiece model and dies with "You're trying to run a `Unigram`
    model but you're file was trained with a different algorithm".
  * Input is space-separated residues prefixed with "<AA2fold>"; rare residues U/Z/O/B
    map to X.
  * Generation is length-pinned: exactly one 3Di token per residue. Without min_length
    the decoder truncates, and a 3Di string shorter than the sequence is useless for a
    register (every downstream index shifts).
  * ProstT5 emits 3Di in lowercase; Foldseek's structural alphabet is uppercase.
"""

import argparse
import os
import re
import sys
import time


def read_fasta(path):
    seqs, name = {}, None
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith(">"):
                name = ln[1:].split()[0]
                seqs[name] = ""
            elif ln and name:
                seqs[name] += ln
    return seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True, help="amino-acid fasta")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--model", default="Rostlab/ProstT5",
                    help="HF id or a local directory holding the ProstT5 weights")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-beams", type=int, default=3,
                    help="beam search width; 1 is greedy")
    ap.add_argument("--max-len", type=int, default=2000,
                    help="skip sequences longer than this")
    ap.add_argument("--half", action="store_true",
                    help="fp16 on GPU; a little faster, slightly different output")
    args = ap.parse_args()

    import torch
    from transformers import T5Tokenizer, T5ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", file=sys.stderr)
    if device == "cpu":
        print("WARNING: ProstT5 on CPU is very slow. Submit to a GPU node.",
              file=sys.stderr)

    # use_fast=False is the fix: load the slow tokenizer, skip the conversion.
    print("loading tokenizer...", file=sys.stderr)
    tok = T5Tokenizer.from_pretrained(args.model, do_lower_case=False, use_fast=False,
                                      legacy=True)
    print("loading model...", file=sys.stderr)
    model = T5ForConditionalGeneration.from_pretrained(args.model).to(device).eval()
    if args.half and device == "cuda":
        model = model.half()
    else:
        model = model.float()

    seqs = read_fasta(args.fasta)
    items = sorted(seqs.items())
    skipped = [n for n, s in items if len(s) > args.max_len]
    items = [(n, s) for n, s in items if len(s) <= args.max_len]
    print(f"{len(items)} sequences to fold"
          + (f", {len(skipped)} skipped as too long" if skipped else ""),
          file=sys.stderr)

    # Group by length so a batch is not dominated by its longest member; the
    # length pinning below is per batch.
    items.sort(key=lambda kv: len(kv[1]))

    f3di = open(args.out + ".3di.fasta", "w")
    faa = open(args.out + ".aa.fasta", "w")
    done = 0
    t0 = time.time()

    for start in range(0, len(items), args.batch_size):
        batch = items[start: start + args.batch_size]
        # One batch, one target length: pad the pin to the longest member and trim
        # each prediction back to its own length afterwards.
        pin = max(len(s) for _, s in batch)

        prepared = ["<AA2fold> " + " ".join(re.sub(r"[UZOB]", "X", s.upper()))
                    for _, s in batch]
        enc = tok.batch_encode_plus(prepared, add_special_tokens=True,
                                    padding="longest", return_tensors="pt").to(device)

        with torch.no_grad():
            gen = model.generate(
                enc.input_ids,
                attention_mask=enc.attention_mask,
                max_length=pin + 1,
                min_length=pin + 1,
                num_beams=args.num_beams,
                do_sample=False,
                early_stopping=False,
                num_return_sequences=1,
            )

        for (name, seq), row in zip(batch, gen):
            pred = tok.decode(row, skip_special_tokens=True).replace(" ", "")
            # strip anything the decoder prepended, keep 3Di letters only
            pred = re.sub(r"[^A-Za-z]", "", pred).upper()
            if len(pred) < len(seq):
                print(f"  WARNING {name}: 3Di {len(pred)} < sequence {len(seq)}, "
                      f"padding with D (most common state)", file=sys.stderr)
                pred = pred + "D" * (len(seq) - len(pred))
            pred = pred[: len(seq)]
            f3di.write(f">{name}\n{pred}\n")
            faa.write(f">{name}\n{seq}\n")
            done += 1

        el = time.time() - t0
        print(f"  {done}/{len(items)}  {el:.0f}s elapsed, "
              f"{el/max(done,1):.1f}s/seq", file=sys.stderr)

    f3di.close()
    faa.close()
    print(f"\nwrote {args.out}.3di.fasta and {args.out}.aa.fasta", file=sys.stderr)
    if skipped:
        print(f"skipped: {skipped}", file=sys.stderr)


if __name__ == "__main__":
    main()
