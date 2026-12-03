#!/usr/bin/env python3
"""
Sample PDBs from each category, keeping only:
- Monomers if category name contains 'monomer', multimers if it contains 'multimer'
- Between RESIDUE_MIN and RESIDUE_MAX residues (inclusive)
- X-ray crystallography only
- Resolution <= MAX_RESOLUTION angstroms
- Confirmed by biological assembly 1 chain count via GraphQL (best-effort;
  CIF parsing at download time is the authoritative check)
Saves pdb_ids.txt (TARGET sample) and pdb_ids_reserve.txt (all passing)
so the download script can pull replacements if CIF chain counts disagree.
"""

import os
import random
import requests
from pathlib import Path

random.seed(42)


def _env(name):
    """A directory this script reads or writes, named in the environment."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set.")
    return value


BASE_DIR = _env("PDB_CATEGORY_DIR")     # per-category candidate PDB id lists
OUTPUT_DIR = _env("SAMPLED_PDBS_DIR")   # where the sampled and reserve lists go

CATEGORIES = [
    "multimers_novel",
    "multimers_similar",
    "monomers_novel",
    "monomers_similar"
]

RESIDUE_MIN = 100
RESIDUE_MAX = 800
MAX_RESOLUTION = 4.5
TARGET = 500
BATCH_SIZE = 500


def batch_get_pdb_info(pdb_ids):
    """
    Fetch residue count, metadata monomer flag, assembly 1 chain count,
    experimental method, and resolution for a list of PDB IDs in one
    GraphQL request.
    Returns: { pdb_id_lower -> (residue_count, meta_is_monomer, assembly_chains, method, resolution) }
    Note: API counts are best-effort; CIF parsing is the authoritative check.
    """
    url = "https://data.rcsb.org/graphql"
    entries_arg = "[" + ", ".join(f'"{p.upper()}"' for p in pdb_ids) + "]"
    query = f"""
    {{
      entries(entry_ids: {entries_arg}) {{
        rcsb_id
        rcsb_entry_info {{
          deposited_polymer_monomer_count
          polymer_entity_count_protein
          experimental_method
          resolution_combined
        }}
        assemblies {{
          rcsb_assembly_info {{
            assembly_id
            polymer_entity_instance_count
          }}
        }}
      }}
    }}
    """

    try:
        response = requests.post(url, json={"query": query}, timeout=60)
        response.raise_for_status()
        data = response.json()
        entries = data.get("data", {}).get("entries", []) or []
    except Exception as e:
        print(f"  Batch API error: {e}")
        return {}

    results = {}
    for entry in entries:
        if not entry:
            continue
        pdb_id = entry["rcsb_id"].lower()
        info = entry.get("rcsb_entry_info") or {}

        residue_count = info.get("deposited_polymer_monomer_count")
        protein_entity_count = info.get("polymer_entity_count_protein")
        meta_is_monomer = (protein_entity_count == 1) if protein_entity_count is not None else None

        # experimental_method may be a list or plain string depending on API version
        methods_raw = info.get("experimental_method")
        if isinstance(methods_raw, list):
            method_str = " ".join(methods_raw).upper() if methods_raw else None
        elif isinstance(methods_raw, str):
            method_str = methods_raw.upper()
        else:
            method_str = None

        # resolution_combined may be a list or a plain float
        resolution_raw = info.get("resolution_combined")
        if isinstance(resolution_raw, list):
            resolution = resolution_raw[0] if resolution_raw else None
        elif isinstance(resolution_raw, (int, float)):
            resolution = resolution_raw
        else:
            resolution = None

        assembly_chains = None
        assemblies = entry.get("assemblies") or []
        for assembly in assemblies:
            asm_info = assembly.get("rcsb_assembly_info") or {}
            if str(asm_info.get("assembly_id", "")).strip() == "1":
                assembly_chains = asm_info.get("polymer_entity_instance_count")
                break
        if assembly_chains is None and assemblies:
            asm_info = assemblies[0].get("rcsb_assembly_info") or {}
            assembly_chains = asm_info.get("polymer_entity_instance_count")

        results[pdb_id] = (residue_count, meta_is_monomer, assembly_chains, method_str, resolution)

    return results


def filter_pdbs(pdb_list, require_monomer):
    """
    Best-effort filter using API data. Returns all passing PDBs.
    The download script does the authoritative CIF-level chain check.
    """
    passing = []
    expected_label = "monomer" if require_monomer else "multimer"

    info_map = {}
    for i in range(0, len(pdb_list), BATCH_SIZE):
        batch = pdb_list[i:i + BATCH_SIZE]
        print(f"  Fetching batch {i // BATCH_SIZE + 1} ({len(batch)} PDBs)...")
        info_map.update(batch_get_pdb_info(batch))

    print(f"  Retrieved info for {len(info_map)} / {len(pdb_list)} PDBs\n")

    for pdb_id in pdb_list:
        entry = info_map.get(pdb_id.lower(), (None, None, None, None, None))
        residue_count, meta_is_monomer, assembly_chains, method_str, resolution = entry

        if residue_count is None or meta_is_monomer is None:
            print(f"  {pdb_id}: skipped (missing metadata)")
            continue

        # X-ray only
        if method_str is None or "X-RAY" not in method_str.upper():
            print(f"  {pdb_id}: {residue_count} res -- REJECTED (method: {method_str})")
            continue

        # Resolution filter
        if resolution is None:
            print(f"  {pdb_id}: {residue_count} res -- REJECTED (no resolution reported)")
            continue
        if resolution > MAX_RESOLUTION:
            print(f"  {pdb_id}: {residue_count} res -- REJECTED (resolution {resolution:.2f} A > {MAX_RESOLUTION} A)")
            continue

        # Oligomeric state from metadata
        if require_monomer and not meta_is_monomer:
            print(f"  {pdb_id}: {residue_count} res -- REJECTED (metadata: not monomeric)")
            continue
        if not require_monomer and meta_is_monomer:
            print(f"  {pdb_id}: {residue_count} res -- REJECTED (metadata: not multimeric)")
            continue

        # Residue range
        if not (RESIDUE_MIN <= residue_count <= RESIDUE_MAX):
            print(f"  {pdb_id}: {residue_count} res -- REJECTED (out of range)")
            continue

        # Best-effort assembly chain check
        if assembly_chains is not None:
            assembly_is_monomer = (assembly_chains == 1)
            if require_monomer and not assembly_is_monomer:
                print(f"  {pdb_id}: {residue_count} res -- REJECTED (assembly 1 reports {assembly_chains} chains)")
                continue
            if not require_monomer and assembly_is_monomer:
                print(f"  {pdb_id}: {residue_count} res -- REJECTED (assembly 1 reports 1 chain)")
                continue

        print(f"  {pdb_id}: {residue_count} res, {resolution:.2f} A, asm_chains={assembly_chains} -- PASS ({expected_label})")
        passing.append(pdb_id)

    return passing


def process_category(category_name):
    """
    Filter PDBs and write two files:
      pdb_ids.txt         -- TARGET randomly sampled PDBs (used first by downloader)
      pdb_ids_reserve.txt -- all remaining passing PDBs (fallback pool for downloader)
    """
    print(f"\n{'='*70}")
    print(f"Processing: {category_name}")
    print(f"{'='*70}")

    require_monomer = "monomer" in category_name.lower()
    oligomer_label = "monomers" if require_monomer else "multimers"
    print(f"Oligomeric state required: {oligomer_label} (inferred from category name)")

    input_file = Path(BASE_DIR) / category_name / "pdb_ids.txt"
    with open(input_file, 'r') as f:
        pdb_list = [line.strip() for line in f if line.strip()]

    print(f"Total PDBs in category: {len(pdb_list)}")
    print(f"\nFiltering for {oligomer_label}, X-ray, resolution <= {MAX_RESOLUTION} A, {RESIDUE_MIN}-{RESIDUE_MAX} res...")

    passing = filter_pdbs(pdb_list, require_monomer)
    print(f"\nPassing filter: {len(passing)} / {len(pdb_list)}")

    if len(passing) == 0:
        print("  No PDBs passed -- skipping category.")
        return 0

    output_dir = Path(OUTPUT_DIR) / f"{category_name}_filtered"
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(passing) >= TARGET:
        sampled = random.sample(passing, TARGET)
        reserve = [p for p in passing if p not in set(sampled)]
        print(f"Sampled {TARGET} from {len(passing)} passing PDBs.")
        print(f"Reserve pool: {len(reserve)} PDBs saved to pdb_ids_reserve.txt")
    else:
        sampled = passing
        reserve = []
        print(f"Warning: only {len(passing)} PDBs passed (target was {TARGET}). Using all; no reserve.")

    with open(output_dir / "pdb_ids.txt", 'w') as f:
        for pdb in sorted(sampled):
            f.write(f"{pdb}\n")

    random.shuffle(reserve)
    with open(output_dir / "pdb_ids_reserve.txt", 'w') as f:
        for pdb in reserve:
            f.write(f"{pdb}\n")

    print(f"Saved {len(sampled)} PDBs to {output_dir / 'pdb_ids.txt'}")
    return len(sampled)


def main():
    print("=" * 70)
    print("SIZE + OLIGOMER + XRAY FILTERED PDB SAMPLING")
    print("=" * 70)
    print(f"Residue range:    {RESIDUE_MIN}-{RESIDUE_MAX}")
    print(f"Method:           X-ray crystallography only")
    print(f"Resolution:       <= {MAX_RESOLUTION} angstroms")
    print(f"Oligomeric state: inferred from category name (monomer*/multimer*)")
    print(f"Assembly check:   best-effort via GraphQL (CIF parsing is authoritative)")
    print(f"Target per category: {TARGET}")
    print(f"Reserve pool: all other passing PDBs saved for download-time fallback")
    print("=" * 70)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    results = {}
    for category in CATEGORIES:
        count = process_category(category)
        results[category] = count

    print(f"\n{'='*70}")
    print("SAMPLING COMPLETE")
    print(f"{'='*70}")
    print(f"Output directory: {OUTPUT_DIR}")
    for category, count in results.items():
        print(f"  - {category}_filtered/: {count} PDBs")
    print("=" * 70)


if __name__ == "__main__":
    main()