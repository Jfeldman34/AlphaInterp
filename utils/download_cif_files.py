#!/usr/bin/env python3
"""
Download biological assembly 1 CIF files for sampled PDBs in each category.
Validates chain counts by parsing ATOM records only in the CIF (protein chains only).
Pulls replacements from pdb_ids_reserve.txt until TARGET valid files are collected.
"""

import requests
import os
import time
from pathlib import Path


def _env(name):
    """A directory this script reads or writes, named in the environment."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set.")
    return value


BASE_DIR = _env("SAMPLED_PDBS_DIR")     # per-category lists of PDB ids
OUTPUT_BASE = _env("CIF_BASE_DIR")      # where the downloaded CIFs are written

CATEGORIES = [
    "monomers_novel_filtered",
    "monomers_similar_filtered"
]

TARGET = 200


def count_protein_chains_in_cif(cif_path):
    """
    Count unique protein chain IDs in assembly 1 CIF by parsing _atom_site,
    looking only at rows where group_PDB == 'ATOM' (ignores HETATM ligands/waters).
    Returns count, or None on error.
    """
    chains = set()

    try:
        with open(cif_path, 'r') as f:
            content = f.read()

        # Find the _atom_site loop block
        blocks = content.split("loop_")
        atom_block = None
        for block in blocks:
            if "_atom_site.group_PDB" in block and "_atom_site.auth_asym_id" in block:
                atom_block = block
                break

        if atom_block is None:
            print(f"    Warning: no _atom_site block found in {cif_path}")
            return None

        # Parse column headers
        lines = atom_block.strip().splitlines()
        columns = []
        data_start = 0
        for i, line in enumerate(lines):
            line = line.strip()
            if line.startswith("_atom_site."):
                columns.append(line)
            elif columns and not line.startswith("_"):
                data_start = i
                break

        if not columns:
            return None

        try:
            group_idx = columns.index("_atom_site.group_PDB")
            chain_idx = columns.index("_atom_site.auth_asym_id")
        except ValueError:
            print(f"    Warning: required columns not found in {cif_path}")
            return None

        # Parse data rows
        for line in lines[data_start:]:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("_"):
                break
            parts = line.split()
            if len(parts) > max(group_idx, chain_idx):
                if parts[group_idx] == "ATOM":
                    chains.add(parts[chain_idx])

    except Exception as e:
        print(f"    Error parsing CIF {cif_path}: {e}")
        return None

    return len(chains) if chains else None


def download_cif(pdb_id, output_dir):
    """
    Download assembly 1 CIF. Returns ("success"|"skipped"|"failed", path_or_None).
    """
    cif_path = Path(output_dir) / f"{pdb_id}.cif"
    if cif_path.is_file():
        return "skipped", cif_path

    url = f"https://files.rcsb.org/download/{pdb_id}-assembly1.cif"
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            cif_path.write_text(response.text)
            return "success", cif_path
        else:
            print(f"    {pdb_id}: download failed (HTTP {response.status_code})")
            return "failed", None
    except requests.exceptions.RequestException as e:
        print(f"    {pdb_id}: download error ({e})")
        return "failed", None


def validate_chains(cif_path, require_monomer):
    """
    Parse CIF ATOM records and check protein chain count matches expected state.
    Returns (is_valid, chain_count).
    """
    chain_count = count_protein_chains_in_cif(cif_path)
    if chain_count is None:
        return False, None
    if require_monomer:
        return chain_count == 1, chain_count
    else:
        return chain_count > 1, chain_count


def process_category(category_name):
    print(f"\n{'='*70}")
    print(f"Processing: {category_name}")
    print(f"{'='*70}")

    require_monomer = "monomer" in category_name.lower()
    oligomer_label = "monomer (1 protein chain)" if require_monomer else "multimer (>1 protein chain)"
    print(f"Oligomeric state check: {oligomer_label}")
    print(f"Counting ATOM records only (excludes HETATM ligands/waters)")

    base = Path(BASE_DIR) / category_name
    output_dir = Path(OUTPUT_BASE) / category_name
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(base / "pdb_ids.txt", 'r') as f:
        primary = [l.strip() for l in f if l.strip()]

    reserve_file = base / "pdb_ids_reserve.txt"
    if reserve_file.exists():
        with open(reserve_file, 'r') as f:
            reserve = [l.strip() for l in f if l.strip()]
    else:
        reserve = []
        print("  Warning: no pdb_ids_reserve.txt found -- cannot pull replacements")

    already_used = set(primary)
    reserve_queue = [p for p in reserve if p not in already_used]

    print(f"Primary list: {len(primary)} PDBs")
    print(f"Reserve pool: {len(reserve_queue)} PDBs")
    print(f"Target:       {TARGET} valid CIFs")
    print("=" * 70)

    successful = 0
    chain_rejected = 0
    failed = 0
    chain_rejected_ids = []
    failed_ids = []

    queue = list(primary)
    processed = set()

    while successful < TARGET and (queue or reserve_queue):
        if not queue:
            batch = reserve_queue[:10]
            reserve_queue = reserve_queue[10:]
            queue.extend(batch)

        pdb_id = queue.pop(0)
        if pdb_id in processed:
            continue
        processed.add(pdb_id)

        result, cif_path = download_cif(pdb_id, output_dir)

        if result == "failed":
            failed += 1
            failed_ids.append(pdb_id)
            time.sleep(0.1)
            continue

        is_valid, chain_count = validate_chains(cif_path, require_monomer)

        if not is_valid:
            expected = "1" if require_monomer else ">1"
            print(f"    {pdb_id}: CHAIN MISMATCH -- expected {expected} protein chain(s), got {chain_count} -- removing, pulling replacement")
            os.remove(cif_path)
            chain_rejected += 1
            chain_rejected_ids.append((pdb_id, chain_count))
            if reserve_queue:
                replacement = reserve_queue.pop(0)
                queue.insert(0, replacement)
        else:
            successful += 1
            print(f"    {pdb_id}: {chain_count} protein chain(s) -- OK [{successful}/{TARGET}]")

        if successful % 50 == 0 and successful > 0:
            print(f"\n  Progress: {successful}/{TARGET} valid CIFs")
            print(f"  Chain rejected: {chain_rejected}, Failed: {failed}\n")

        time.sleep(0.1)

    print(f"\n{'='*70}")
    print(f"Category complete: {category_name}")
    print(f"{'='*70}")
    print(f"Valid CIFs collected:  {successful} / {TARGET}")
    print(f"Chain rejected:        {chain_rejected}")
    print(f"Download failures:     {failed}")
    print(f"Total files in dir:    {len(list(output_dir.glob('*.cif')))}")

    if chain_rejected_ids:
        with open(output_dir / "chain_rejected.txt", 'w') as f:
            for pid, count in chain_rejected_ids:
                f.write(f"{pid}\t{count} protein chains\n")
        print(f"Chain-rejected log:    {output_dir}/chain_rejected.txt")

    if failed_ids:
        with open(output_dir / "failed_downloads.txt", 'w') as f:
            for pid in failed_ids:
                f.write(f"{pid}\n")

    if successful < TARGET:
        print(f"  WARNING: reserve exhausted before reaching {TARGET}. Only {successful} collected.")

    return {"successful": successful, "chain_rejected": chain_rejected, "failed": failed}


def main():
    print("=" * 70)
    print("DOWNLOAD BIOLOGICAL ASSEMBLY 1 CIFs WITH CHAIN VALIDATION")
    print("=" * 70)
    print(f"Input base:  {BASE_DIR}")
    print(f"Output base: {OUTPUT_BASE}")
    print(f"Target per category: {TARGET} valid CIFs")
    print("Chain validation: ATOM records only (protein chains, excludes HETATM)")
    print("=" * 70)

    Path(OUTPUT_BASE).mkdir(parents=True, exist_ok=True)

    all_results = {}
    for category in CATEGORIES:
        all_results[category] = process_category(category)

    print(f"\n{'='*70}")
    print("ALL DOWNLOADS COMPLETE")
    print(f"{'='*70}")
    total_ok = total_rejected = total_failed = 0
    for category, r in all_results.items():
        print(f"\n{category}:")
        print(f"  Valid:          {r['successful']}")
        print(f"  Chain rejected: {r['chain_rejected']}")
        print(f"  Failed:         {r['failed']}")
        total_ok       += r['successful']
        total_rejected += r['chain_rejected']
        total_failed   += r['failed']
    print(f"\nGRAND TOTAL: {total_ok} valid, {total_rejected} chain-rejected, {total_failed} failed")
    print("=" * 70)


if __name__ == "__main__":
    main()