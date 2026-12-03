#!/usr/bin/env python3
"""
Extract protein sequences from CIF files and match to complete FASTA sequences from RCSB.
Uses sequence alignment to match CIF chains (which may have missing residues) to full FASTA sequences.
Prioritizes: alignment score, length similarity, identity percentage, and coverage.
Creates AlphaFold3 JSON format files.
"""

import os
import json
import random
import requests
import re
from pathlib import Path
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1
from Bio import pairwise2
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
random.seed(42)

def _env(name):
    """A directory this script reads or writes, named in the environment."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set.")
    return value

# PATHS
CIF_BASE_DIR = _env("CIF_BASE_DIR")          # per-category directories of CIFs
OUTPUT_BASE_DIR = _env("OUTPUT_BASE_DIR")    # where the AF3 input JSON is written

CATEGORIES = [
    "monomers_novel_filtered",
    "monomers_similar_filtered"
]

# DNA/RNA detection patterns
dna_pattern = re.compile(r'\|\s*DNA\s*\|', re.IGNORECASE)
rna_pattern = re.compile(r'\|\s*RNA\s*\|', re.IGNORECASE)


def detect_sequence_type(sequence, header=""):
    """
    Detect if sequence is protein, DNA, or RNA.
    Returns 'protein' or None (to skip DNA/RNA).
    """
    sequence_upper = sequence.upper()
    
    # Check header first for DNA/RNA
    if header and (dna_pattern.search(header) or rna_pattern.search(header)):
        return None  # Skip DNA/RNA
    
    # Check sequence composition
    nucleotide_set_rna = set('UGAC')
    nucleotide_set_dna = set('TGAC')
    
    seq_set = set(sequence_upper)
    
    # Skip if RNA or DNA
    if seq_set <= nucleotide_set_rna or seq_set <= nucleotide_set_dna:
        return None
    
    # Check if predominantly nucleotides (>90%) - skip these
    nucleotide_chars = sum(1 for c in sequence_upper if c in 'ATUGC')
    if len(sequence) > 0 and (nucleotide_chars / len(sequence)) > 0.9:
        return None
    
    return 'protein'


def extract_sequences_from_cif(cif_file_path):
    """
    Extract protein sequences from CIF file.
    Returns dict of {chain_id: sequence}
    """
    try:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure("protein", cif_file_path)
        model = structure[0]
        
        chain_sequences = {}
        for chain in model:
            sequence = ""
            for residue in chain:
                if is_aa(residue, standard=True):
                    try:
                        sequence += seq1(residue.get_resname())
                    except KeyError:
                        sequence += "X"
            
            if sequence and len(sequence) > 10:  # Only protein chains with >10 residues
                if detect_sequence_type(sequence) == 'protein':
                    chain_sequences[chain.get_id()] = sequence
        
        return chain_sequences
    except Exception as e:
        logger.error(f"  Error reading CIF file {cif_file_path}: {e}")
        return {}


def fetch_fasta_from_rcsb(pdb_id):
    """
    Fetch all FASTA sequences from RCSB for a given PDB ID.
    Returns list of sequences (just the sequences, no chain IDs needed).
    """
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id}/display"
    
    try:
        response = requests.get(url, timeout=15)
        if response.status_code != 200:
            logger.warning(f"  Failed to fetch FASTA for {pdb_id}: status {response.status_code}")
            return None
        
        fasta_text = response.text
        sequences = []
        current_header = None
        current_sequence = []
        
        for line in fasta_text.split('\n'):
            line = line.strip()
            if line.startswith('>'):
                # Save previous sequence if exists
                if current_sequence:
                    seq = ''.join(current_sequence)
                    if detect_sequence_type(seq, current_header) == 'protein':
                        sequences.append(seq)
                
                current_header = line
                current_sequence = []
            elif line:
                current_sequence.append(line)
        
        # Save last sequence
        if current_sequence:
            seq = ''.join(current_sequence)
            if detect_sequence_type(seq, current_header) == 'protein':
                sequences.append(seq)
        
        return sequences if sequences else None
        
    except Exception as e:
        logger.error(f"  Error fetching FASTA for {pdb_id}: {e}")
        return None


def find_best_matching_fasta(cif_sequence, fasta_sequences):
    """
    Find the FASTA sequence that best matches the CIF sequence.
    Prioritizes: 1) Alignment score, 2) Length similarity, 3) Identity percentage, 4) Coverage
    Returns (best_fasta_sequence, metrics_dict, has_tie)
    """
    if not fasta_sequences:
        return None, {}, False
    
    matches = []
    for fasta_seq in fasta_sequences:
        # Use global alignment
        alignments = pairwise2.align.globalxx(cif_sequence, fasta_seq)
        
        if alignments:
            aln = alignments[0]
            score = aln.score
            
            # Calculate length difference
            len_diff = abs(len(cif_sequence) - len(fasta_seq))
            
            # Calculate identity percentage
            aligned_cif = aln[0]
            aligned_fasta = aln[1]
            matches_count = sum(1 for a, b in zip(aligned_cif, aligned_fasta) 
                              if a == b and a != '-')
            identity_pct = (matches_count / len(cif_sequence) * 100) if len(cif_sequence) > 0 else 0
            
            # Calculate coverage (what % of CIF sequence aligned without gaps)
            non_gap_cif = sum(1 for c in aligned_cif if c != '-')
            coverage_pct = (non_gap_cif / len(cif_sequence) * 100) if len(cif_sequence) > 0 else 0
            
            matches.append({
                'sequence': fasta_seq,
                'score': score,
                'len_diff': len_diff,
                'identity_pct': identity_pct,
                'coverage_pct': coverage_pct
            })
    
    if not matches:
        return None, {}, False
    
    # Sort by: 
    # 1. Alignment score (higher is better) - most important
    # 2. Length difference (smaller is better) - break ties
    # 3. Identity percentage (higher is better)
    # 4. Coverage percentage (higher is better)
    matches.sort(key=lambda x: (-x['score'], x['len_diff'], -x['identity_pct'], -x['coverage_pct']))
    
    best = matches[0]
    best_score = best['score']
    
    # Check for ties (same score and similar length)
    ties = [m for m in matches 
            if m['score'] == best_score and abs(m['len_diff'] - best['len_diff']) <= 5]
    has_tie = len(ties) > 1
    
    metrics = {
        'score': best['score'],
        'identity_pct': best['identity_pct'],
        'coverage_pct': best['coverage_pct'],
        'len_diff': best['len_diff'],
        'cif_len': len(cif_sequence),
        'fasta_len': len(best['sequence'])
    }
    
    return best['sequence'], metrics, has_tie


def generate_random_seed():
    """The model seed written into each AF3 input.

    MODEL_SEED=random draws a fresh seed per protein; otherwise MODEL_SEED is
    used for every protein, and defaults to 1. Both papers fold at seed 1.
    """
    setting = os.environ.get("MODEL_SEED", "1")
    if setting.lower() == "random":
        return random.randint(0, 4294967295)
    return int(setting)


def create_protein_json_object(pdb_id, cif_chains, fasta_sequences):
    """
    Create AlphaFold3 JSON format for a protein.
    Matches CIF chains to complete FASTA sequences.
    Returns (json_object, warnings_list)
    """
    random_seed = generate_random_seed()
    sequences = []
    warnings = []
    
    for chain_id, cif_seq in sorted(cif_chains.items()):
        best_fasta, metrics, has_tie = find_best_matching_fasta(cif_seq, fasta_sequences)
        
        if best_fasta is None:
            warnings.append(f"Chain {chain_id}: No matching FASTA sequence found")
            continue
        
        # Log tie information
        if has_tie:
            score = metrics.get('score', 0)
            warnings.append(f"Chain {chain_id}: Multiple sequences with similar scores (score={score}) - chose by length similarity")
        
        # Create protein object with matched FASTA sequence
        protein_obj = {
            "protein": {
                "id": chain_id,
                "sequence": best_fasta,  # Use complete FASTA sequence
                "modifications": [],
                "unpairedMsa": None,
                "pairedMsa": None,
                "templates": None
            }
        }
        sequences.append(protein_obj)
    
    if not sequences:
        return None, warnings
    
    json_obj = {
        "name": pdb_id,
        "modelSeeds": [random_seed],
        "sequences": sequences,
        "bondedAtomPairs": None,
        "userCCD": None,
        "dialect": "alphafold3",
        "version": 1
    }
    
    return json_obj, warnings


def normalize_chain_ids(protein_list):
    """
    Normalize chain IDs in protein JSON objects to ensure they are alphanumeric and uppercase only.
    Removes non-alphanumeric characters (e.g., 'A-2' becomes 'A2', 'A-3' becomes 'A3').
    
    Args:
        protein_list: List of protein JSON objects
        
    Returns:
        Modified protein_list with normalized chain IDs
    """
    for protein_obj in protein_list:
        if 'sequences' not in protein_obj:
            continue
        
        for seq in protein_obj['sequences']:
            if 'protein' in seq and 'id' in seq['protein']:
                old_id = seq['protein']['id']
                
                # Remove non-alphanumeric characters and ensure uppercase
                new_id = re.sub(r'[^A-Z0-9]', '', old_id.upper())
                
                # Only log if there was a change
                if old_id != new_id:
                    seq['protein']['id'] = new_id
                    logger.info(f"  Normalized chain ID '{old_id}' -> '{new_id}' in {protein_obj.get('name', 'unknown')}")
    
    return protein_list


def process_category(category_name):
    """
    Process all CIF files in a category and create JSON file.
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"Processing category: {category_name}")
    logger.info(f"{'='*70}")
    
    # Input directory with CIF files
    cif_dir = Path(CIF_BASE_DIR) / category_name
    
    if not cif_dir.exists():
        logger.error(f"CIF directory not found: {cif_dir}")
        return
    
    # Get all CIF files
    cif_files = list(cif_dir.glob("*.cif"))
    logger.info(f"Found {len(cif_files)} CIF files to process")
    
    if not cif_files:
        logger.warning(f"No CIF files found in {cif_dir}")
        return
    
    successful_proteins = []
    failed_proteins = []
    proteins_with_warnings = []
    
    for i, cif_file in enumerate(cif_files, 1):
        pdb_id = cif_file.stem.replace('-assembly1', '')  # Remove -assembly1 suffix if present
        
        if i % 50 == 0 or i == 1:
            logger.info(f"[{i}/{len(cif_files)}] Processing {pdb_id}...")
        
        # Extract sequences from CIF
        cif_chains = extract_sequences_from_cif(cif_file)
        
        if not cif_chains:
            logger.warning(f"  No protein chains found in CIF for {pdb_id}")
            failed_proteins.append(pdb_id)
            continue
        
        # Fetch FASTA sequences from RCSB
        fasta_sequences = fetch_fasta_from_rcsb(pdb_id)
        
        if not fasta_sequences:
            logger.warning(f"  No FASTA data for {pdb_id}")
            failed_proteins.append(pdb_id)
            time.sleep(0.2)
            continue
        
        # Create JSON by matching CIF chains to FASTA sequences
        protein_object, warnings = create_protein_json_object(pdb_id, cif_chains, fasta_sequences)
        
        if protein_object is None:
            logger.warning(f"  Failed to create JSON for {pdb_id}")
            logger.info(f"\n{'='*70}")
            logger.info(f"ERROR: {pdb_id}")
            logger.info(f"{'='*70}")
            logger.info(f"CIF chains: {list(cif_chains.keys())}")
            logger.info(f"FASTA sequences: {len(fasta_sequences)}")
            if warnings:
                logger.info(f"Warnings: {warnings}")
            logger.info(f"{'='*70}\n")
            failed_proteins.append(pdb_id)
            time.sleep(0.2)
            continue
        
        # Log warnings (ties only)
        if warnings:
            logger.warning(f"  Warnings for {pdb_id}:")
            for warning in warnings:
                logger.warning(f"    {warning}")
            logger.info(f"\n{'='*70}")
            logger.info(f"WARNING JSON: {pdb_id}")
            logger.info(f"{'='*70}")
            for warning in warnings:
                logger.info(f"  {warning}")
            logger.info(json.dumps(protein_object, indent=2))
            logger.info(f"{'='*70}\n")
            proteins_with_warnings.append(pdb_id)
        
        successful_proteins.append(protein_object)
        
        if i % 50 == 0 or i == 1:
            seed_value = protein_object["modelSeeds"][0]
            chain_count = len(protein_object["sequences"])
            logger.info(f"  ? {pdb_id}: {chain_count} chains (seed: {seed_value})")
        
        # Rate limiting
        time.sleep(0.2)
    
    # NORMALIZE CHAIN IDs - Remove non-alphanumeric characters
    logger.info(f"\nNormalizing chain IDs...")
    successful_proteins = normalize_chain_ids(successful_proteins)
    
    # Save to JSON file
    output_dir = Path(OUTPUT_BASE_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / f"{category_name}.json"
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(successful_proteins, f, indent=2)
        logger.info(f"\n? Saved {len(successful_proteins)} proteins to {output_file}")
    except Exception as e:
        logger.error(f"Error saving JSON file: {e}")
        return
    
    # Save failed/warning lists
    if failed_proteins:
        failed_file = output_dir / f"{category_name}_failed.txt"
        with open(failed_file, 'w') as f:
            for pdb_id in failed_proteins:
                f.write(f"{pdb_id}\n")
        logger.info(f"Saved {len(failed_proteins)} failed PDB IDs to {failed_file}")
    
    if proteins_with_warnings:
        warnings_file = output_dir / f"{category_name}_warnings.txt"
        with open(warnings_file, 'w') as f:
            for pdb_id in proteins_with_warnings:
                f.write(f"{pdb_id}\n")
        logger.info(f"Saved {len(proteins_with_warnings)} PDB IDs with warnings to {warnings_file}")
    
    logger.info(f"\nCategory summary:")
    logger.info(f"  Total CIF files: {len(cif_files)}")
    logger.info(f"  Successful: {len(successful_proteins)}")
    logger.info(f"  Failed: {len(failed_proteins)}")
    logger.info(f"  With warnings (ties): {len(proteins_with_warnings)}")
    
    return {
        "total": len(cif_files),
        "successful": len(successful_proteins),
        "failed": len(failed_proteins),
        "warnings": len(proteins_with_warnings)
    }


def main():
    logger.info("="*70)
    logger.info("CIF TO ALPHAFOLD3 JSON CONVERTER (with FASTA matching)")
    logger.info("="*70)
    logger.info(f"CIF directory: {CIF_BASE_DIR}")
    logger.info(f"Output directory: {OUTPUT_BASE_DIR}")
    logger.info("Matching CIF sequences to complete FASTA sequences")
    logger.info("Prioritizing: alignment score, length similarity, identity, coverage")
    logger.info("="*70)
    
    all_results = {}
    
    for category in CATEGORIES:
        results = process_category(category)
        if results:
            all_results[category] = results
    
    # Final summary
    logger.info(f"\n{'='*70}")
    logger.info("? ALL PROCESSING COMPLETE!")
    logger.info(f"{'='*70}")
    
    total_cifs = 0
    total_success = 0
    total_failed = 0
    total_warnings = 0
    
    for category, results in all_results.items():
        logger.info(f"\n{category}:")
        logger.info(f"  Total: {results['total']}")
        logger.info(f"  Successful: {results['successful']}")
        logger.info(f"  Failed: {results['failed']}")
        logger.info(f"  With warnings (ties): {results['warnings']}")
        
        total_cifs += results['total']
        total_success += results['successful']
        total_failed += results['failed']
        total_warnings += results['warnings']
    
    logger.info(f"\n{'='*70}")
    logger.info("GRAND TOTAL:")
    logger.info(f"  Total CIF files: {total_cifs}")
    logger.info(f"  Successfully converted: {total_success}")
    logger.info(f"  Failed: {total_failed}")
    logger.info(f"  With warnings (ties): {total_warnings}")
    logger.info(f"\nOutput JSON files saved to: {OUTPUT_BASE_DIR}")
    logger.info(f"{'='*70}")


if __name__ == "__main__":
    main()