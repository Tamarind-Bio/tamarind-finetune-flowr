"""Generate or score ligands with a model this tool trained: the built-in `flowr` tool, finetuned checkpoint only.

Ported from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8:
  tool_scripts/run-flowr.sh               the flowr.gen.generate_from_pdb / flowr.predict.predict_from_pdb calls, the
                                          conditional-generation flags, the half-batch OOM retry, the error markers, the
                                          optional PoseBusters filter
  get_inputs.py Inputs.flowr              input staging, the prior center, the sb-denovo pocket-anchor placeholder ligand
  process_outputs.py process_flowr and _mint_docked_complexes
                                          predictions.csv from the SDF's affinity tags, one docked complex PDB per molecule
The upstream source patches the wrapper applied at job time are applied at image build instead (build_tools/patch_flowr.py).

NOT here: ligand-only generation (`lb`: a different architecture and checkpoint, built-in tool only), the chemspace
visualisation, and the runtime-cap wind-down (a sentinel only the built-in platform worker writes).

This class is plain (no @tm decorator): config.json declares the block by hand because a decorator cannot declare files.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tamarind as tm

import docked_pdb

FLOWR_ROOT = os.environ.get("FLOWR_ROOT", "/opt/flowr_root")
MODEL_FILENAME = "model.ckpt"
SIDECAR_NAME = "tamarind_sidecar.json"
TAGS = ["pic50", "pki", "pkd", "pec50"]
CONDITIONAL_MODES = {
    "scaffold_hopping", "scaffold_elaboration", "linker_inpainting", "fragment_inpainting", "core_growing",
    "interaction_conditional", "fragment_growing", "substructure_inpainting", "off",
}


class FlowrInputError(ValueError):
    """A user input the tool cannot run with; the message is shown as is."""


class FlowrPredictor:
    def load(self, artifact_dir) -> None:
        directory = Path(artifact_dir)
        self.ckpt = directory / MODEL_FILENAME
        if not self.ckpt.is_file():
            raise FileNotFoundError(f"{self.ckpt} is missing: this directory was not written by tamarind-finetune-flowr")
        sidecar = directory / SIDECAR_NAME
        self.sidecar = json.loads(sidecar.read_text()) if sidecar.is_file() else {}

    def predict(self, inputs: dict) -> list[dict]:
        task = str(_input(inputs, "flowrTask", "generate")).strip().lower()
        input_type = str(_input(inputs, "inputType", "sb-ref")).strip().lower()
        if task not in ("generate", "affinity"):
            raise FlowrInputError(f"flowrTask must be generate or affinity, got {task!r}.")
        if input_type == "lb":
            raise FlowrInputError(
                "Ligand-only (lb) mode doesn't support finetuned models: finetuning targets the pocket checkpoint, not "
                "the mol checkpoint lb uses. Use the built-in flowr tool for lb, or choose sb-ref or sb-denovo.")
        if input_type not in ("sb-ref", "sb-denovo"):
            raise FlowrInputError(f"unknown inputType {input_type!r} (expected sb-ref or sb-denovo).")
        if task == "affinity" and input_type != "sb-ref":
            raise FlowrInputError(
                "Affinity task requires 'Structure + reference ligand' input mode (sb-ref): "
                f"{input_type} has no way to define both the receptor pocket and the ligand set.")

        work = Path(os.environ.get("FLOWR_WORK_DIR", "/tmp/flowr_pred_work"))
        shutil.rmtree(work, ignore_errors=True)
        staged, save_dir = work / "inputs", work / "out"
        staged.mkdir(parents=True)
        save_dir.mkdir(parents=True)
        out = Path(tm.run_dir())
        for stale in [*out.glob("samples_*"), *out.glob("*_DOCKED.pdb"), out / "gen_lig_with_aff.sdf"]:
            if stale.is_file():
                stale.unlink()

        stage_inputs(inputs, input_type, staged)
        pocket_cutoff = _number(_input(inputs, "pocketCutoff", 7), "pocketCutoff")
        if input_type == "sb-denovo":
            write_placeholder_ligand(inputs, staged, pocket_cutoff, _int(_input(inputs, "numHeavyAtoms", 25), "numHeavyAtoms"))

        batch_cost = 20  # a VRAM knob with no form field in the built-in tool (run-flowr.sh batchCost default)
        cmd = self.command(task, input_type, inputs, staged, save_dir, pocket_cutoff, batch_cost)
        run_flowr(cmd, input_type, task, batch_cost, pocket_cutoff, int(_input(inputs, "numMolecules", 10)))

        if _truthy(_input(inputs, "posebustersFilter", False)) and task != "affinity":
            posebusters_filter(save_dir, staged / "input.pdb")

        sdf = pick_sdf(save_dir, task)
        rows = predictions_rows(sdf)
        if task != "affinity":
            rows = mint_docked_complexes(rows, sdf, staged / "input.pdb", out)
        else:
            for row in rows:
                row.pop("_enum_index", None)
        for path in save_dir.glob("*.sdf"):
            shutil.copyfile(path, out / path.name)
        return rows

    # -- command -----------------------------------------------------------------------------------------------

    def command(self, task, input_type, inputs, staged: Path, save_dir: Path, pocket_cutoff, batch_cost) -> list[str]:
        py = [sys.executable, "-m"]
        if task == "affinity":
            return [*py, "flowr.predict.predict_from_pdb", "--pdb_file", str(staged / "input.pdb"),
                    "--ligand_file", str(staged / "ref_ligand.sdf"), "--multiple_ligands", "--arch", "pocket",
                    "--pocket_type", "holo", "--pocket_noise", "fix", "--cut_pocket", "--pocket_cutoff", str(pocket_cutoff),
                    "--gpus", "1", "--batch_cost", str(batch_cost), "--seed", "42", "--ckpt_path", str(self.ckpt),
                    "--save_dir", str(save_dir)]
        mode = str(_input(inputs, "conditionalMode", "off") or "off")
        if input_type == "sb-denovo":
            mode = "off"
        cond = conditional_args(mode, inputs, staged)
        extra = extra_args(input_type, inputs, cond)
        ligand = staged / ("prior_center_ligand.sdf" if input_type == "sb-denovo" else "ref_ligand.sdf")
        cmd = [*py, "flowr.gen.generate_from_pdb", "--pdb_file", str(staged / "input.pdb"), "--ligand_file", str(ligand),
               "--arch", "pocket", "--pocket_type", "holo", "--cut_pocket", "--pocket_cutoff", str(pocket_cutoff),
               "--gpus", "1", "--num_workers", "4", "--batch_cost", str(batch_cost), "--ckpt_path", str(self.ckpt),
               "--save_dir", str(save_dir), "--max_sample_iter", "20", "--coord_noise_scale",
               str(_number(_input(inputs, "diversityNoise", 0.1), "diversityNoise")),
               "--sample_n_molecules_per_target", str(_int(_input(inputs, "numMolecules", 10), "numMolecules")),
               "--integration_steps", str(_int(_input(inputs, "integrationSteps", 100), "integrationSteps")),
               "--categorical_strategy", "uniform-sample", *extra]
        if input_type == "sb-ref":
            cmd += cond
        return cmd


# ------------------------------------------------------------------------------------------------ inputs


def _input(inputs: dict, name: str, default):
    """A declared input: the inputs.json value, else the environment variable of the same name (non-file inputs can
    arrive only in the environment, tamarind-cli #56), else the default."""
    value = inputs.get(name)
    if value is None or (isinstance(value, str) and not value.strip()):
        value = os.environ.get(name)
    return default if value is None or (isinstance(value, str) and not value.strip()) else value


def _truthy(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def _number(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise FlowrInputError(f"{name} must be a number, got {value!r}.") from None
    if not math.isfinite(number):
        raise FlowrInputError(f"{name} must be finite, got {value!r}.")
    return number


def _int(value, name: str) -> int:
    return int(_number(value, name))


def _file(inputs: dict, name: str) -> str:
    path = str(_input(inputs, name, "") or "")
    return path if path and Path(path).is_file() else ""


def stage_inputs(inputs: dict, input_type: str, staged: Path) -> None:
    """Get_inputs.flowr: the protein, the reference ligand (SDF only), the optional prior center."""
    pdb = _file(inputs, "pdbFile")
    if not pdb:
        raise FlowrInputError("a protein structure (pdbFile) is required.")
    shutil.copyfile(pdb, staged / "input.pdb")
    ligand = _file(inputs, "referenceLigandFile")
    if input_type != "sb-denovo":
        if not ligand:
            raise FlowrInputError("a reference ligand (referenceLigandFile, SDF) is required for sb-ref.")
        if not ligand.lower().endswith(".sdf"):
            raise FlowrInputError(f"The reference ligand must be an SDF file (.sdf); got {os.path.basename(ligand)}.")
        shutil.copyfile(ligand, staged / "ref_ligand.sdf")
    center_file = _file(inputs, "priorCenterFile")
    if center_file:
        shutil.copyfile(center_file, staged / "prior_center.xyz")
    coords = prior_center_coords(inputs)
    if coords is not None and not (staged / "prior_center.xyz").exists():
        cx, cy, cz = coords
        (staged / "prior_center.xyz").write_text(f"1\nprior_center\nX  {cx:.3f}  {cy:.3f}  {cz:.3f}\n")


def prior_center_coords(inputs: dict) -> tuple[float, float, float] | None:
    text = str(_input(inputs, "priorCenter", "") or "").strip()
    parts = text.split()
    if len(parts) == 3:
        try:
            return float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            print(f"[flowr] ignoring malformed priorCenter: {text!r}", flush=True)
    return None


def write_placeholder_ligand(inputs: dict, staged: Path, pocket_cutoff: float, n_heavy: int) -> None:
    """sb-denovo has no reference ligand: a pocket-anchor placeholder (a carbon cluster at the prior center, sized by
    numHeavyAtoms so FLOWR's size prior matches) defines the pocket by proximity (get_inputs.flowr)."""
    center = prior_center_coords(inputs)
    if center is None:
        raise FlowrInputError(
            "Structure-only (sb-denovo) mode requires a prior center (priorCenter: 'x y z' inside the binding pocket).")
    cx, cy, cz = center
    limit = pocket_cutoff + 5.0
    min_d_sq = math.inf
    with open(staged / "input.pdb") as handle:
        for line in handle:
            if not line.startswith("ATOM  "):
                continue
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            min_d_sq = min(min_d_sq, (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
            if min_d_sq <= 1.0:
                break
    if min_d_sq == math.inf:
        raise FlowrInputError(
            "sb-denovo mode: protein file (pdbFile) contains no ATOM records, cannot verify the prior center is in a pocket.")
    if min_d_sq > limit**2:
        raise FlowrInputError(
            f"Structure-only (sb-denovo) prior center ({cx:.2f}, {cy:.2f}, {cz:.2f}) is {math.sqrt(min_d_sq):.1f}A from the "
            f"nearest protein atom (limit {limit:.1f}A = pocketCutoff {pocket_cutoff:.1f}A + 5A margin). Place it closer "
            "to the protein surface and resubmit.")
    n_atoms = max(6, min(60, n_heavy))
    side = 1
    while side**3 < n_atoms:
        side += 1
    spacing = 0.4 / max(1, (math.sqrt(3) * (side - 1) / 2.0)) if side > 1 else 0.0
    atoms: list[tuple[float, float, float]] = []
    for k in range(side):
        for j in range(side):
            for i in range(side):
                if len(atoms) < n_atoms:
                    atoms.append((cx + (i - (side - 1) / 2.0) * spacing, cy + (j - (side - 1) / 2.0) * spacing,
                                  cz + (k - (side - 1) / 2.0) * spacing))
    n_bonds = n_atoms - 1
    atom_lines = "".join(f"{x:10.4f}{y:10.4f}{z:10.4f} C   0  0  0  0  0  0  0  0  0  0  0  0\n" for x, y, z in atoms)
    bond_lines = "".join(f"{i + 1:3d}{i + 2:3d}  1  0\n" for i in range(n_bonds))
    (staged / "prior_center_ligand.sdf").write_text(
        "placeholder\n     RDKit          3D\n\n"
        f"{n_atoms:3d}{n_bonds:3d}  0  0  0  0  0  0  0  0999 V2000\n{atom_lines}{bond_lines}M  END\n$$$$\n")
    print(f"[flowr] sb-denovo: wrote {n_atoms}-atom pocket-anchor placeholder at ({cx:.2f}, {cy:.2f}, {cz:.2f})", flush=True)


# ------------------------------------------------------------------------------------------------ command flags


def conditional_args(mode: str, inputs: dict, staged: Path) -> list[str]:
    args: list[str] = []
    if mode == "substructure_inpainting":
        atoms = " ".join(re.sub(r"[^0-9]+", " ", str(_input(inputs, "substructureAtoms", ""))).split())
        if not atoms:
            raise FlowrInputError("'Substructure inpainting' needs at least one atom selected on the reference ligand.")
        args += ["--substructure_inpainting", "--substructure", *atoms.split()]
    elif mode in ("scaffold_hopping", "scaffold_elaboration", "linker_inpainting", "fragment_inpainting"):
        args.append(f"--{mode}")
    elif mode == "core_growing":
        args.append("--core_growing")
        index = _input(inputs, "ringSystemIndexing", "")
        if str(index) != "":
            args += ["--ring_system_indexing", str(_int(index, "ringSystemIndexing"))]
    elif mode == "interaction_conditional":
        args.append("--interaction_conditional")
        if _truthy(_input(inputs, "computeInteractions", True)):
            args.append("--compute_interactions")
    elif mode == "fragment_growing":
        args.append("--fragment_growing")
        grow = _input(inputs, "growSize", "")
        if str(grow) != "":
            args += ["--grow_size", str(_int(grow, "growSize"))]
        if (staged / "prior_center.xyz").is_file():
            args += ["--prior_center_file", str(staged / "prior_center.xyz")]
    elif mode not in ("off", ""):
        print(f"WARNING: unknown conditionalMode '{mode}'; generating unconditionally.", file=sys.stderr, flush=True)
    return args


def extra_args(input_type: str, inputs: dict, cond: list[str]) -> list[str]:
    args: list[str] = []
    if _truthy(_input(inputs, "sampleMolSizes", True)):
        args.append("--sample_mol_sizes")
    # `_input` already turns a missing or blank value into "": a numeric 0 is a real seed and must not become one.
    seed = str(_input(inputs, "seed", "")).strip()
    if seed.lower() in ("", "none", "null"):
        seed = str(random.randint(0, 2**31 - 2))
    print(f"flowr seed: {seed}", flush=True)
    args += ["--seed", str(_int(seed, "seed"))]
    if _truthy(_input(inputs, "filterValidUnique", True)):
        args.append("--filter_valid_unique")
    if _truthy(_input(inputs, "filterDiversity", False)):
        args += ["--filter_diversity", "--diversity_threshold", str(_number(_input(inputs, "diversityThreshold", 0.9), "diversityThreshold"))]
    if _truthy(_input(inputs, "filterCondSubstructure", False)) and cond:
        args.append("--filter_cond_substructure")
    if input_type == "sb-ref":
        if _truthy(_input(inputs, "anisotropicPrior", False)):
            args.append("--anisotropic_prior")
        if _truthy(_input(inputs, "refLigandComPrior", False)):
            args += ["--ref_ligand_com_prior", "--ref_ligand_com_noise_std",
                     str(_number(_input(inputs, "refLigandComNoiseStd", 0.05), "refLigandComNoiseStd"))]
        if _truthy(_input(inputs, "interactionRecovery", False)):
            args.append("--compute_interaction_recovery")
    if _truthy(_input(inputs, "addHydrogens", True)):
        args.append("--add_hs")
    geometry = str(_input(inputs, "geometryOptimization", "none"))
    if geometry == "in-pocket-rdkit":
        args.append("--optimize_gen_ligs")
    elif geometry == "in-pocket-hs":
        args.append("--optimize_gen_ligs_hs")
    elif geometry not in ("none", ""):
        print(f"WARNING: unknown geometryOptimization '{geometry}'; skipping.", file=sys.stderr, flush=True)
    return args


# ------------------------------------------------------------------------------------------------ running


def _stream(cmd: list[str], env: dict) -> tuple[int, str]:
    proc = subprocess.Popen(cmd, cwd=FLOWR_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    assert proc.stdout is not None
    lines = []
    for line in proc.stdout:
        lines.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
    return proc.wait(), "".join(lines)


def run_flowr(cmd: list[str], input_type: str, task: str, batch_cost: int, pocket_cutoff: float, num_molecules: int) -> None:
    """run_pocket_flowr of the wrapper: run, retry once at half the batch on a CUDA OOM, and turn the log's known
    failures into messages about the input."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [FLOWR_ROOT, os.environ.get("PYTHONPATH", "")]))}
    rc, log = _stream(cmd, env)
    if rc == 0:
        return
    half = batch_cost // 2
    if half >= 1 and re.search(r"CUDA out of memory|OutOfMemoryError", log):
        print(f"=== [flowr] CUDA OOM at batch_cost={batch_cost}; retrying once at batch_cost={half} ===", flush=True)
        retry = [str(half) if prev == "--batch_cost" else arg for prev, arg in zip(["", *cmd], cmd, strict=False)]
        rc, log = _stream(retry, {**env, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        if rc == 0:
            return
    if "TypeError: exceptions must derive from BaseException" in log:
        rounds = len(re.findall("Sampling iteration", log))
        rates = re.findall(r"Validity rate: ([0-9.]+)", log)
        found, hint = f"did not collect {num_molecules} valid molecules", "Try fewer molecules."
        if rates and all(rate == "0.0" for rate in rates):
            found, hint = "found no valid molecule", "Check the reference ligand file."
            if input_type == "sb-denovo":
                hint = "Check the protein file and that the prior center sits inside the binding pocket."
        raise FlowrInputError(f"FLOWR {found} in {rounds} sampling rounds (its limit) and returned none. {hint}")
    if "mask[torch.tensor(substructure_atoms)] = 1" in log:
        oob = re.findall(r"index (\d+) is out of bounds for dimension 0 with size (\d+)", log)
        if oob and int(oob[-1][1]) >= 1:
            index, size = oob[-1]
            raise FlowrInputError(
                f"Substructure atom {index} is not on the reference ligand, which has {size} atoms numbered 0 to "
                f"{int(size) - 1} (hydrogens not counted). Pick atoms in the 2D depiction or count from 0.")
    if "'NoneType' object has no attribute 'remove_hs'" in log:
        if re.search(r"Could not read ligand from|Could not process provided ligand molecule", log):
            raise FlowrInputError(
                "The reference ligand file could not be read as a molecule. Upload a single valid 3D SDF (a PDB or SMILES "
                "file renamed to .sdf will not parse).")
        if "Too small or empty pocket after processing" in log:
            where = "of the prior center" if input_type == "sb-denovo" else "of the reference ligand"
            raise FlowrInputError(
                f"Too few protein residues lie within the pocket cutoff ({pocket_cutoff:g} A) {where}. Place it inside the "
                "binding site, in the protein file's coordinates, or raise the pocket cutoff.")
    if re.search(r"CUDA out of memory|OutOfMemoryError", log):
        raise RuntimeError(f"CUDA out of memory: FLOWR ran out of GPU memory (rc={rc}).")
    raise RuntimeError(f"{' '.join(cmd[1:3])} failed (rc={rc}); see the log above.")


def posebusters_filter(save_dir: Path, pdb: Path, timeout_seconds: int = 3600) -> None:
    """Rewrite the delivered SDF keeping only molecules that pass every PoseBusters check (run-flowr.sh): the upstream
    --filter_pb_valid flag only touches the intermediate _hs_optimized files."""
    main = next((p for p in sorted(save_dir.glob("samples_*.sdf")) if "optimized" not in p.name), None)
    if main is None:
        return
    script = (
        "import os, sys\n"
        "from posebusters import PoseBusters\n"
        "from rdkit import Chem\n"
        "sdf, pdb = sys.argv[1], sys.argv[2]\n"
        "mols = list(Chem.SDMolSupplier(sdf, removeHs=False, sanitize=False))\n"
        "try:\n"
        "    df = PoseBusters(config='dock').bust(mol_pred=sdf, mol_cond=pdb)\n"
        "except Exception as e:\n"
        "    print(f'WARN: posebustersFilter skipped (bust failed: {type(e).__name__}: {e})', file=sys.stderr); sys.exit(0)\n"
        "if len(df) != len(mols):\n"
        "    print(f'WARN: posebustersFilter skipped (row count mismatch: {len(df)} vs {len(mols)})', file=sys.stderr); sys.exit(0)\n"
        "kept = [m for i, m in enumerate(mols) if m is not None and all(bool(v) for v in df.iloc[i].values\n"
        "        if isinstance(v, bool) or hasattr(v, 'item'))]\n"
        "total = len([m for m in mols if m is not None])\n"
        "if total and not kept:\n"
        "    print(f'ERROR: the PoseBusters filter removed all {total} generated molecules. Turn posebustersFilter off to keep them.', file=sys.stderr); sys.exit(3)\n"
        "w = Chem.SDWriter(sdf + '.pbfilter.tmp')\n"
        "[w.write(m) for m in kept]\n"
        "w.close()\n"
        "os.replace(sdf + '.pbfilter.tmp', sdf)\n"
        "print(f'posebustersFilter: kept {len(kept)}/{total} PB-valid molecules')\n"
    )
    try:
        done = subprocess.run([sys.executable, "-c", script, str(main), str(pdb)], cwd=FLOWR_ROOT, check=False, timeout=timeout_seconds,
                              capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        print(f"WARN: posebustersFilter skipped (PoseBusters did not finish in {timeout_seconds}s); the SDF is unfiltered.",
              file=sys.stderr, flush=True)
        return
    print(done.stdout, end="", flush=True)
    print(done.stderr, end="", file=sys.stderr, flush=True)
    if done.returncode != 0:
        raise FlowrInputError(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "posebustersFilter failed")


# ------------------------------------------------------------------------------------------------ outputs


def pick_sdf(save_dir: Path, task: str) -> Path:
    if task == "affinity":
        candidates = sorted(save_dir.glob("gen_lig_with_aff.sdf"))
    else:
        candidates = sorted(p for p in save_dir.glob("samples_*.sdf") if "optimized" not in p.name)
    candidates = candidates or sorted(save_dir.glob("*.sdf"))
    if not candidates:
        raise RuntimeError("FLOWR wrote no SDF")
    return candidates[0]


def predictions_rows(sdf: Path) -> list[dict]:
    """process_flowr: one row per molecule with its affinity tags; names are the SDF's when unique, else positional."""
    from rdkit import Chem

    mols = list(Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=False))
    raw_names = [m.GetProp("_Name").strip() if (m is not None and m.HasProp("_Name") and m.GetProp("_Name").strip()) else ""
                 for m in mols]
    n_valid = sum(1 for m in mols if m is not None)
    names_unique = len({n for n in raw_names if n}) == n_valid
    rows = []
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        name = raw_names[i] if (names_unique and raw_names[i]) else f"ligand_{i + 1}"
        try:
            smiles = Chem.MolToSmiles(mol)
        except Exception:  # noqa: BLE001
            smiles = ""
        row = {"molecule": name, "smiles": smiles}
        for tag in TAGS:
            if mol.HasProp(tag):
                try:
                    row[tag] = float(mol.GetProp(tag))
                except ValueError:
                    row[tag] = mol.GetProp(tag)
            else:
                row[tag] = None
        # pdb_filepath is declared for every row in config.json (after the tags, as the built-in's column order has it):
        # mint_docked_complexes fills it for generated molecules, and an affinity result (no complexes are minted) leaves it
        # blank rather than dropping the column.
        row["pdb_filepath"] = None
        row["_enum_index"] = i
        rows.append(row)
    return rows


def mint_docked_complexes(rows: list[dict], sdf: Path, receptor: Path, out: Path) -> list[dict]:
    """_mint_docked_complexes: merge each generated molecule with the receptor into <JobName>_sample_<i>_DOCKED.pdb (i is
    the 1-based SDF position, as in the built-in tool) and add a pdb_filepath column. Non-fatal per molecule."""
    from rdkit import Chem

    job_name = re.sub(r"[^A-Za-z0-9_.-]", "_", os.environ.get("JOB_NAME") or os.environ.get("JobName") or "flowr")
    mols = list(Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=False))
    for row in rows:
        index = row.pop("_enum_index")
        row["pdb_filepath"] = None
        mol = mols[index]
        sample = index + 1
        merged = f"{job_name}_sample_{sample}_DOCKED.pdb"
        ligand_pdb = out / f".ligand_sample_{sample}.pdb"
        try:
            ligand_pdb.write_text(Chem.MolToPDBBlock(mol))
            if docked_pdb.merge_receptor_and_ligand_pdb(str(receptor), str(ligand_pdb), str(out / merged), normalize_ligand=True):
                row["pdb_filepath"] = merged
        except Exception as exc:  # noqa: BLE001 - a failed merge must not fail the prediction
            print(f"sample {sample} merge failed (non-fatal): {exc}", flush=True)
        finally:
            ligand_pdb.unlink(missing_ok=True)
    return rows
