#!/usr/bin/env python3
"""
MCP Server for Boltz2 that exposes a unified prediction tool.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TypedDict

import yaml
import json
from loguru import logger

# It's better to handle dependency installation outside the script,
# but we can check for them and provide helpful messages.
try:
    import nanoid
    from dp.agent.server import CalculationMCPServer
except ImportError as e:
    print(f"Import Error: {e}. Please install missing packages (e.g., pip install nanoid loguru dp-agent-server pyyaml).")
    sys.exit(1)

# --- Argument Parsing and Server Setup ---

def parse_args():
    """Parse command line arguments for MCP server."""
    parser = argparse.ArgumentParser(description="MCP Server for Boltz2 Prediction")
    parser.add_argument('--port', type=int, default=50003, help='Server port (default: 50003)')
    parser.add_argument('--host', default='0.0.0.0', help='Server host (default: 0.0.0.0)')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level (default: INFO)')
    try:
        args, _ = parser.parse_known_args()
    except SystemExit:
        class Args:
            port = 50003
            host = '0.0.0.0'
            log_level = 'INFO'
        args = Args()
    return args

args = parse_args()
mcp = CalculationMCPServer("boltz_server", host=args.host, port=args.port)

# --- Logging Setup ---

logger.remove()
logger.add(sys.stderr, level=args.log_level)
logger.add("logs/mcp_boltz_{time}.log", level="DEBUG", retention="3 days", rotation="10 MB")
logger.info(f"Boltz2 MCP Server initializing on {args.host}:{args.port} with log level {args.log_level}")

# --- Scratch Directory ---

MCP_SCRATCH = os.getenv("MCP_SCRATCH", "./")
Path(MCP_SCRATCH).mkdir(parents=True, exist_ok=True)
logger.info(f"Using scratch directory: {MCP_SCRATCH}")

# --- Type Definitions for Tool Input ---

class SequenceInput(TypedDict):
    id: str
    type: Literal["protein", "ligand"]
    sequence: str

class TemplateInput(TypedDict, total=False):
    path: Path
    force: bool
    threshold: float

class PocketContact(TypedDict):
    chain_id: str
    res_id: int

class PocketConstraint(TypedDict):
    binder_id: str
    contacts: List[PocketContact]
    max_distance: Optional[float]

# --- MCP Tool Definition ---

@mcp.tool()
def run_prediction(
    sequences: List[SequenceInput],
    job_name: str,
    affinity_binder_id: Optional[str] = None,
    templates: Optional[List[TemplateInput]] = None,
    pocket_constraints: Optional[List[PocketConstraint]] = None,
    use_msa: bool = True,
    recycling_steps: int = 3,
) -> Dict[str, Any]:
    """
    Runs a Boltz2 prediction task, supporting single proteins, multimers, templates, and constraints.

    Args:
        sequences (List[SequenceInput]): A list of all molecular sequences in the system.
        job_name (str): A unique name for the prediction job.
        affinity_binder_id (Optional[str]): The 'id' of the single 'ligand' chain for which to predict binding affinity.
        templates (Optional[List[TemplateInput]]): A list of template objects to guide the prediction.
        pocket_constraints (Optional[List[PocketConstraint]]): A list of pocket constraints to guide ligand binding.
        use_msa (bool): Whether to use the MSA server for the prediction. Defaults to True.
        recycling_steps (int): Number of recycles for the model. Defaults to 3.

    Returns:
        A dictionary containing the status and results of the prediction.

    Usage Examples:

    1. Monomer Prediction:
    ```python
    run_prediction(
        job_name="monomer_example",
        sequences=[
            {"id": "A", "type": "protein", "sequence": "PIAQIHILEGRSDEQKETLIREVSEAISRSLDAPLTSVRVIITEMAKGHFGIGGELASK"}
        ]
    )
    ```

    2. Multimer (Dimer) Prediction:
    ```python
    run_prediction(
        job_name="dimer_example",
        sequences=[
            {"id": "A", "type": "protein", "sequence": "MVTPEGNVSLVDESLLVG..."},
            {"id": "B", "type": "protein", "sequence": "MRYAFAAEATTCNAFWRNV..."}
        ]
    )
    ```

    3. Protein-Ligand Affinity Prediction:
    ```python
    run_prediction(
        job_name="dimer_ligand_affinity_example",
        sequences=[
            {"id": "PROA", "type": "protein", "sequence": "MVTPEGNV..."},
            {"id": "LIG1", "type": "ligand", "sequence": "N[C@@H](Cc1ccc(O)cc1)C(=O)O"}
        ],
        affinity_binder_id="LIG1"
    )
    ```

    4. Pocket Constraint Prediction:
    ```python
    run_prediction(
        job_name="pocket_constraint_example",
        sequences=[
            {"id": "PROA", "type": "protein", "sequence": "PIAQIHILEGRSDEQKETLIREVSEAISRSLDAPLTSVRVIITEMAKGHFGIGGELASK"},
            {"id": "LIG1", "type": "ligand", "sequence": "N[C@@H](Cc1ccc(O)cc1)C(=O)O"}
        ],
        pocket_constraints=[
            {
                "binder_id": "LIG1",
                "contacts": [
                    {"chain_id": "PROA", "res_id": 8},
                    {"chain_id": "PROA", "res_id": 42}
                ]
            }
        ]
    )
    ```
    """
    job_id = f"{job_name}_{nanoid.generate(size=8)}"
    job_dir = Path(MCP_SCRATCH) / job_id
    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"[{job_id}] Created job directory: {job_dir}")

        # --- Build YAML Configuration from Inputs ---
        config = {'version': 1} # Boltz2 features like affinity/constraints require version 2
        
        # 1. Sequences
        yaml_sequences = []
        for seq_input in sequences:
            seq_type = seq_input['type']
            seq_id = seq_input['id']
            sequence = seq_input['sequence']
            
            entry = {'id': seq_id}
            if seq_type == 'ligand':
                if '(' in sequence or 'c' in sequence or 'C' in sequence or '[' in sequence:
                    entry['smiles'] = sequence
                else:
                    entry['ccd'] = sequence
            else:
                entry['sequence'] = sequence
                # msa handling is now done via CLI flag
            yaml_sequences.append({seq_type: entry})
        config['sequences'] = yaml_sequences

        # 2. Templates
        if templates:
            yaml_templates = []
            for template in templates:
                path = Path(template['path'])
                ext = path.suffix.lower()
                t_entry = {}
                if ext == '.pdb':
                    t_entry['pdb'] = str(path)
                elif ext in ['.cif', '.mmcif']:
                    t_entry['cif'] = str(path)
                else:
                    return {"status": "error", "message": f"Unsupported template file extension: {ext}"}
                
                if 'force' in template: t_entry['force'] = template['force']
                if 'threshold' in template: t_entry['threshold'] = template['threshold']
                yaml_templates.append(t_entry)
            config['templates'] = yaml_templates

        # 3. Affinity
        if affinity_binder_id:
            config['properties'] = [{'affinity': {'binder': affinity_binder_id}}]

        # 4. Pocket Constraints
        if pocket_constraints:
            yaml_constraints = []
            for constraint in pocket_constraints:
                contacts_list = [[c['chain_id'], c['res_id']] for c in constraint['contacts']]
                pocket_dict = {
                    'binder': constraint['binder_id'],
                    'contacts': contacts_list
                }
                if 'max_distance' in constraint and constraint['max_distance'] is not None:
                    pocket_dict['max_distance'] = constraint['max_distance']
                yaml_constraints.append({'pocket': pocket_dict})
            config['constraints'] = yaml_constraints

        # --- Write Config File ---
        config_path = job_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, sort_keys=False, default_flow_style=False)
        logger.info(f"[{job_id}] Generated config file at {config_path}")
        logger.debug(f"[{job_id}] Config content:\n{yaml.dump(config, sort_keys=False)}")

        # --- Run Boltz2 Subprocess using the 'boltz predict' CLI ---
        output_dir = job_dir / "output"
        output_dir.mkdir()
        
        command = [
            "boltz", "predict",
            str(config_path),
            "--out_dir", str(output_dir),
            "--recycling_steps", str(recycling_steps)
        ]
        if use_msa:
            command.append("--use_msa_server")

        logger.info(f"[{job_id}] Executing command: {' '.join(command)}")
        
        process = subprocess.run(command, capture_output=True, text=True, check=False)
        logger.debug(f"[{job_id}] Boltz2 stdout:\n{process.stdout}")
        logger.debug(f"[{job_id}] Boltz2 stderr:\n{process.stderr}")

        if process.returncode != 0:
            error_message = f"Boltz2 process failed with exit code {process.returncode}.\n" \
                            f"Stderr:\n{process.stderr}\n" \
                            f"Stdout:\n{process.stdout}"
            logger.error(f"[{job_id}] {error_message}")
            return {"status": "error", "message": error_message}

        logger.info(f"[{job_id}] Boltz2 process completed successfully.")

        # --- Process and Return Results ---
        # The output format is now controlled by boltz, let's find the primary result file
        # which could be .cif or .pdb
        result_files = list(output_dir.glob("**/*_model_0.cif")) 
        if not result_files:
             return {"status": "error", "message": "Prediction finished, but no output structure file was found."}
        
        result_path = result_files[0]
        
        result_pack = {
            "status": "success",
            "message": f"Prediction successful.",
            "output_directory": output_dir,
            "result_file": result_path
        }
        if affinity_binder_id:
            # Attempt to read affinity result
            affinity_file = list(output_dir.glob("**/affinity_config.json"))
            if affinity_file:
                with open(affinity_file[0], 'r') as f:
                    affinity_data = f.read()
                    affinity_data = json.loads(affinity_data)
                result_pack['affinity_probability'] = affinity_data["affinity_probability_binary"]
                result_pack['affinity_results'] = affinity_data["affinity_pred_value"]
                result_pack['affinity_results_in_kcal_mol'] = 1.364 * (6.0 - affinity_data["affinity_pred_value"])
            else:
                result_pack['affinity_results'] = "Affinity results file not found."
        return result_pack

    except Exception as e:
        logger.exception(f"[{job_id}] An unexpected error occurred in run_prediction.")
        return {"status": "error", "message": f"An unexpected error occurred: {str(e)}"}

# --- Main Execution Block ---

if __name__ == "__main__":
    logger.info("Starting Boltz2 MCP Server...")
    #result = run_prediction(
    #    job_name="pocket_constraint_example",
    #    sequences=[
    #        {"id": "PROA", "type": "protein", "sequence": "PIAQIHILEGRSDEQKETLIREVSEAISRSLDAPLTSVRVIITEMAKGHFGIGGELASK"},
    #        {"id": "LIG1", "type": "ligand", "sequence": "N[C@@H](Cc1ccc(O)cc1)C(=O)O"}
    #    ],
    #    pocket_constraints=[
    #        {
    #            "binder_id": "LIG1",
    #            "contacts": [
    #                {"chain_id": "PROA", "res_id": 8},
    #                {"chain_id": "PROA", "res_id": 42}
    #            ]
    #        }
    #    ]
    #)
    #outdir = Path(MCP_SCRATCH) / "dimer_example_c8YJpyR2" / "output"
    #result = list(outdir.glob("**/*_model_0.cif"))
    #logger.info(f"Test run result: {result}")
    mcp.run(transport="sse")


    