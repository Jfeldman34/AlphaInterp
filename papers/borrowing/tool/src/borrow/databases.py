"""Structure databases to search for donors.

A database is a Foldseek database on local disk, registered here under a short
name. Nothing is downloaded unless asked for, and which databases exist is
entirely the user's choice: the two papers used AlphaFold DB Swiss-Prot for
general proteins and BFVD for viral ones, but any Foldseek database works.

The registry is a YAML file, by default ~/.borrow/databases.yaml, overridden by
$BORROW_HOME.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

# Friendly name -> the name `foldseek databases` knows it by. Anything not
# listed here can still be registered with `borrow db add`.
DOWNLOADABLE = {
    "swissprot": "Alphafold/Swiss-Prot",
    "uniprot": "Alphafold/UniProt",
    "uniprot50": "Alphafold/UniProt50",
    "proteome": "Alphafold/Proteome",
    "pdb": "PDB",
    "cath50": "CATH50",
    "bfvd": "BFVD",
    "esmatlas30": "ESMAtlas30",
}


def home() -> Path:
    return Path(os.environ.get("BORROW_HOME", Path.home() / ".borrow"))


def registry_path() -> Path:
    return home() / "databases.yaml"


def load() -> dict:
    p = registry_path()
    if not p.is_file():
        return {}
    loaded = yaml.safe_load(p.read_text()) or {}
    if not isinstance(loaded, dict):
        sys.exit(f"{p} should map database names to paths.")
    return loaded


def save(reg: dict) -> None:
    p = registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(reg, sort_keys=True))


def add(name: str, path: str | os.PathLike) -> Path:
    """Register an existing Foldseek database."""
    p = Path(path).expanduser().resolve()
    if not (p.parent.is_dir() and any(p.parent.glob(p.name + "*"))):
        sys.exit(f"No Foldseek database found at {p}. The path is the database "
                 f"prefix, the same string you would pass to `foldseek search`.")
    reg = load()
    reg[name] = str(p)
    save(reg)
    return p


def remove(name: str) -> None:
    reg = load()
    if name not in reg:
        sys.exit(f"{name!r} is not registered. Known: {', '.join(sorted(reg)) or 'none'}")
    del reg[name]
    save(reg)


def resolve(name: str) -> Path:
    """The database's path, or an error naming what is registered."""
    reg = load()
    if name not in reg:
        known = ", ".join(sorted(reg)) or "none"
        extra = ""
        if name in DOWNLOADABLE:
            extra = (f"\n{name!r} can be fetched with: "
                     f"borrow db download {name} --to <directory>")
        sys.exit(f"{name!r} is not registered. Known: {known}{extra}")
    p = Path(reg[name])
    if not any(p.parent.glob(p.name + "*")):
        sys.exit(f"{name!r} is registered at {p}, but nothing is there.")
    return p


def download(name: str, to: str | os.PathLike, threads: int = 8) -> Path:
    """Fetch a database through `foldseek databases`, then register it."""
    if name not in DOWNLOADABLE:
        sys.exit(f"No download is known for {name!r}. Build it yourself with "
                 f"`foldseek createdb`, then `borrow db add {name} <prefix>`.\n"
                 f"Downloadable: {', '.join(sorted(DOWNLOADABLE))}")
    if not shutil.which("foldseek"):
        sys.exit("foldseek is not on PATH.")
    out = Path(to).expanduser().resolve() / name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".tmp_{name}"
    cmd = ["foldseek", "databases", DOWNLOADABLE[name], str(out), str(tmp),
           "--threads", str(threads)]
    print(" ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    add(name, out)
    return out


def describe() -> str:
    reg = load()
    if not reg:
        return (f"No databases registered in {registry_path()}.\n"
                f"  borrow db add <name> <foldseek-db-prefix>\n"
                f"  borrow db download swissprot --to <directory>")
    width = max(len(k) for k in reg)
    lines = [f"{registry_path()}", ""]
    for k in sorted(reg):
        p = Path(reg[k])
        mark = "" if any(p.parent.glob(p.name + "*")) else "   (MISSING)"
        lines.append(f"  {k:<{width}}  {p}{mark}")
    return "\n".join(lines)
