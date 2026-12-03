import os
import sys

import yaml

# This file lives in the AlphaFold 3 checkout and calls run_alphafold.py by
# relative path, so it runs from its own directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
print(os.getcwd())

import os
import subprocess
import fcntl
import json
import tempfile

# -- Configuration -------------------------------------------------------------

# No path is written in this file. Paths are read from configs/alphafold.yaml at
# the repository root (or the file named by AF3_CONFIG), and each can be
# overridden for a single run by the environment variable named beside it.
_CONFIG_PATH = os.environ.get(
    "AF3_CONFIG", os.path.join(_HERE, "..", "..", "configs", "alphafold.yaml"))


def _load_config(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        sys.exit(f"{path} must map setting names to values.")
    return loaded


_CONFIG = _load_config(_CONFIG_PATH)


def _setting(key, env, required=True):
    """Environment variable first, then the YAML; stop if a required one is missing."""
    value = os.environ.get(env) or _CONFIG.get(key)
    if required and not value:
        sys.exit(f"'{key}' is not set: add it to {os.path.normpath(_CONFIG_PATH)} "
                 f"or set {env} for this run.")
    return str(value) if value else ""


# Set AF3_EMPTY_MSA=1 to erase both unpairedMsa and pairedMsa before inference,
# running AF3 in single-sequence mode with zero evolutionary information.
EMPTY_MSA = os.environ.get("AF3_EMPTY_MSA", "0") == "1"

base_directory = _setting("feature_dir", "AF3_FEATURE_DIR")

# Output directory is automatically suffixed with _nomsa when EMPTY_MSA=True
# so MSA and no-MSA runs never overwrite each other.
_output_base = _setting("output_dir", "AF3_OUTPUT_DIR")
output_dir   = _output_base.rstrip("/") + ("_nomsa/" if EMPTY_MSA else "/")

# If set, process ONLY feature dirs whose name contains this string.
ONLY_PROTEIN = os.environ.get("AF3_ONLY_PROTEIN", "")

model_dir = _setting("model_dir", "AF3_MODEL_DIR")
db_dir    = _setting("db_dir", "AF3_DB_DIR", required=False)

# -- Locking helpers -----------------------------------------------------------

def get_processing_file_path(feature_dir_path):
    suffix = "_nomsa" if EMPTY_MSA else ""
    return os.path.join(feature_dir_path, f"inference_processing_file{suffix}.txt")


def try_claim_for_processing(processing_file, object_name):
    """Atomically claim a protein for processing. Returns True if claimed."""
    try:
        os.makedirs(os.path.dirname(processing_file), exist_ok=True)
        with open(processing_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            current_objects = f.read().splitlines()
            if object_name in current_objects:
                fcntl.flock(f, fcntl.LOCK_UN)
                print(f"{object_name} already being processed by another instance")
                return False
            f.write(object_name + "\n")
            fcntl.flock(f, fcntl.LOCK_UN)
            print(f"Successfully claimed {object_name} for processing")
            return True
    except Exception as e:
        print(f"Error claiming {object_name}: {e}")
        return False


def remove_from_processing(processing_file, object_name):
    """Remove a protein from the processing file when done."""
    try:
        with open(processing_file, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            current_objects = f.read().splitlines()
            f.seek(0)
            f.truncate()
            for obj in current_objects:
                if obj != object_name:
                    f.write(obj + "\n")
            fcntl.flock(f, fcntl.LOCK_UN)
            print(f"Removed {object_name} from processing")
    except FileNotFoundError:
        print(f"Processing file not found when trying to remove {object_name}")
    except Exception as e:
        print(f"Error removing {object_name} from processing: {e}")


# -- JSON preprocessing --------------------------------------------------------

def clear_templates(json_obj):
    """Replace any 'templates' field in sequence entries with an empty list."""
    for seq_entry in json_obj.get('sequences', []):
        for mol_type in seq_entry:
            mol = seq_entry[mol_type]
            if isinstance(mol, dict) and 'templates' in mol:
                mol['templates'] = []
    return json_obj


def clear_msa(json_obj):
    """
    Replace both unpairedMsa and pairedMsa with empty strings for all chains.
    This puts AF3 into single-sequence mode with zero evolutionary information.
    Only applied when EMPTY_MSA=True.
    """
    for seq_entry in json_obj.get('sequences', []):
        for mol_type in seq_entry:
            mol = seq_entry[mol_type]
            if isinstance(mol, dict):
                if 'unpairedMsa' in mol:
                    mol['unpairedMsa'] = ""
                if 'pairedMsa' in mol:
                    mol['pairedMsa'] = ""
    return json_obj


# -- Main ----------------------------------------------------------------------

def main():
    feature_dir_path = base_directory
    processing_file  = get_processing_file_path(feature_dir_path)

    print(f"EMPTY_MSA = {EMPTY_MSA}")
    print(f"Output directory: {output_dir}")

    for subdir in os.listdir(feature_dir_path):
        # run a single protein when AF3_ONLY_PROTEIN is set (interventions)
        if ONLY_PROTEIN and ONLY_PROTEIN not in subdir:
            continue
        subfolder_path = os.path.join(feature_dir_path, subdir)
        if not os.path.isdir(subfolder_path):
            continue

        json_files = [f for f in os.listdir(subfolder_path) if f.endswith("data.json")]
        if not json_files:
            print(f"No data.json file found in {subdir}, skipping.")
            continue

        json_path = os.path.join(subfolder_path, json_files[0])
        with open(json_path, 'r') as f:
            json_obj = json.load(f)

        protein_id             = json_obj['name']
        output_dir_check       = os.path.join(output_dir, protein_id)
        output_lower_dir_check = os.path.join(output_dir, protein_id.lower())

        if os.path.isdir(output_dir_check) or os.path.isdir(output_lower_dir_check):
            print(f"A model has already been generated for {protein_id}")
            continue

        if not try_claim_for_processing(processing_file, protein_id):
            continue

        # Double-check after claiming
        if os.path.isdir(output_dir_check) or os.path.isdir(output_lower_dir_check):
            print(f"A model was generated for {protein_id} while we were claiming it")
            remove_from_processing(processing_file, protein_id)
            continue

        sequences = json_obj.get('sequences', [])
        contains_ligand = any('ligand' in seq for seq in sequences)
        print(f"Processing {protein_id} | ligands: {contains_ligand} | empty_msa: {EMPTY_MSA}")

        # Preprocessing
        json_obj = clear_templates(json_obj)
        if EMPTY_MSA:
            json_obj = clear_msa(json_obj)

        temp_file_path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
                json.dump(json_obj, temp_file)
                temp_file_path = temp_file.name

            command = [
                "python", "run_alphafold.py",
                f"--json_path={temp_file_path}",
                f"--model_dir={model_dir}",
                *([f"--db_dir={db_dir}"] if db_dir else []),
                f"--output_dir={output_dir}",
                "--norun_data_pipeline",
                "--save_intermediates=true",
                "--num_diffusion_samples=1",
                # ONE embedder pass. model.py: num_iter = num_recycles + 1,
                # so 0 -> a single pass. Interventions inject a fixed Delta
                # computed from the first pass; with recycling that stale
                # increment gets re-added to representations that have
                # already drifted, which dilutes the effect.
                f"--num_recycles={os.environ.get('AF3_NUM_RECYCLES', '0')}",
                "--save_distogram=true",
                "--force_output_dir=true",
            ]

            subprocess.run(command, check=True)
            print(f"Successfully generated model for {protein_id}")

        except subprocess.CalledProcessError as e:
            print(f"Error running AlphaFold for {protein_id}: {e}")
        except Exception as e:
            print(f"Unexpected error for {protein_id}: {e}")
        finally:
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            remove_from_processing(processing_file, protein_id)


if __name__ == '__main__':
    main()