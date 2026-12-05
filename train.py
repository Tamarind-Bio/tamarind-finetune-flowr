"""FLOWR.root finetuning (LoRA adapter or full retrain) on your own protein-ligand complexes, as a Tamarind training tool.

A port of the built-in `flowr-finetune` tool (tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8,
tool_scripts/run-flowr-finetune.sh and run_scripts/flowr_select_checkpoint.py) around upstream's trainer
(jule-c/flowr_root, `python -m flowr.finetune`). Steps, as in the built-in tool (flowr_prep.py has the data steps):

  1. unzip the complexes, pair PDB and SDF by stem (at least 4 pairs), strip hydrogens, merge an optional metadata CSV
     into SDF tags, split 90/10 in sorted order (the LAST files validate), write pocket sidecars, preprocess to .smol,
     generate the statistics files;
  2. train from the baked flowr_root.ckpt (the upstream trainer was patched at image build, see build_tools/patch_flowr.py;
     its metrics reach Tamarind through flowr_tracking.py);
  3. choose the checkpoint with the built-in tool's conservative selector (best EMA checkpoint only when it beats the last
     one by 2 standard errors over at least 20 validation complexes, otherwise the last) and register it as the model.

Objective: val/pb_validity (max), the metric upstream's checkpoint callback monitors. It is PoseBusters plausibility of
generated ligands, not the finetuning objective, and the validation set is the last 10% of the files by name (one complex
for fewer than 20 pairs): see the README.

This file declares the finetune block in config.json instead of `@tm` decorators (the predictor writes structure files, which
a decorator cannot declare). `tm.hyperparameters()` then returns only what the platform's file carries, so the declared
defaults live here (DEFAULTS) and a test keeps them equal to config.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tamarind as tm
from tamarind.finetune.runtime import metrics_file

import flowr_prep
import flowr_select_checkpoint as selector
import tm_track

APP = Path(__file__).resolve().parent
TOOL = "flowr-finetune"
OBJECTIVE = ("val/pb_validity", "max")

# Same names and defaults as config.json finetune.hyperparameters (and the built-in form).
DEFAULTS = {"finetuneMode": "lora", "epochs": 30, "lr": 0.0001, "batchCost": 4, "loraRank": 16, "loraAlpha": 32}

FLOWR_ROOT = os.environ.get("FLOWR_ROOT", "/opt/flowr_root")
BASE_CKPT = os.environ.get("FLOWR_BASE_CKPT", "/opt/flowr/weights/flowr_root.ckpt")  # baked at build, outside /app
MODEL_FILENAME = "model.ckpt"


def main() -> None:
    from tamarind.finetune import predict

    if predict.is_predicting():  # no @tm.training_run wrapper here, so the switch is explicit (the SDK does the same)
        predict.run_from_environment()
        return
    try:
        run(hyperparameters())
    except flowr_prep.FlowrInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None


def hyperparameters() -> dict:
    """The declared defaults, then the platform's typed file (tm.hyperparameters() reads it), else the environment
    variable of the same name (the SDK's order for decorated tools; with no decorators it only returns the file)."""
    values = dict(DEFAULTS)
    if os.environ.get("TAMARIND_HYPERPARAMETERS"):
        values.update({k: v for k, v in tm.hyperparameters().items() if k in DEFAULTS})
        return values
    for name, default in DEFAULTS.items():
        raw = os.environ.get(name)
        if raw is None or raw == "":
            continue
        values[name] = raw if isinstance(default, str) else (int(float(raw)) if isinstance(default, int) else float(raw))
    return values


def _env(name: str) -> str:
    return str(os.environ.get(name) or "").strip()


def train_args(hp: dict, data_dir: Path, save_dir: Path) -> list[str]:
    """The upstream flags, mirroring finetune.sl / finetune_lora.sl with the loss weights upstream used for pocket + affinity."""
    args = [
        "--arch", "pocket", "--pocket_noise", "fix", "--seed", "42", "--exp_name", "flowr-finetune",
        "--run_name", _env("JobName") or _env("JOB_NAME") or "user-finetune",
        "--ckpt_path", BASE_CKPT, "--load_pretrained_ckpt", "--gpus", "1", "--num_workers", "4",
        "--batch_cost", str(int(hp["batchCost"])), "--acc_batches", "2", "--val_batch_cost", str(int(hp["batchCost"])),
        "--coord_loss_weight", "3.0", "--type_loss_weight", "1.0", "--bond_loss_weight", "3.0",
        "--charge_loss_weight", "2.0", "--bond_angle_loss_weight", "10.0", "--bond_angle_huber_delta", "0.5",
        "--bond_length_loss_weight", "5.0", "--hybridization_loss_weight", "1.0",
        "--distance_loss_weight_lig_pocket", "10.0", "--coord_noise_std_dev", "0.3",
        "--coord_noise_schedule", "constant_decay", "--coord_noise_scale", "0.0", "--pocket_coord_noise_std", "0.0",
        "--time_alpha", "2.0", "--time_beta", "1.0", "--epochs", str(int(hp["epochs"])), "--val_check_epochs", "2",
        "--dataset", "spindr", "--use_smol", "--data_path", str(data_dir), "--save_dir", str(save_dir),
        "--use_ema", "--ema_decay", "0.998", "--lr", repr(float(hp["lr"])), "--lr_schedule", "exponential",
        "--lr_gamma", "0.995", "--permutation_alignment", "--mixed_uncond_inpaint", "--fragment_inpainting",
        "--fragment_growing", "--scaffold_hopping", "--scaffold_elaboration", "--predict_affinity",
        "--affinity_loss_weight", "3.0",
    ]
    if str(hp["finetuneMode"]).lower() == "lora":
        args += ["--lora_finetuning", "--lora_rank", str(int(hp["loraRank"])), "--lora_alpha", str(int(hp["loraAlpha"])),
                 "--anisotropic_prior", "--ref_ligand_com_prior", "--ref_ligand_com_noise_std", "0.2"]
        print(f"=== [flowr-finetune] LoRA rank={hp['loraRank']} alpha={hp['loraAlpha']} epochs={hp['epochs']} ===", flush=True)
    else:
        print(f"=== [flowr-finetune] full finetune epochs={hp['epochs']} ===", flush=True)
    return args


def _flowr_env(work: Path) -> dict:
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [FLOWR_ROOT, str(APP), os.environ.get("PYTHONPATH", "")])),
        # build_trainer's MLFlowLogger keeps its runs under the cwd unless told otherwise; recent mlflow rejects the
        # local file store unless this opt-out is set.
        "MLFLOW_ALLOW_FILE_STORE": "true",
        "MLFLOW_TRACKING_URI": f"file:{work / 'mlruns'}",
    }


def _run(cmd: list[str], env: dict, *, log: Path | None = None) -> int:
    out = open(log, "w", encoding="utf-8", errors="replace") if log else None  # noqa: SIM115
    try:
        proc = subprocess.Popen(cmd, cwd=FLOWR_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            if out:
                out.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        return proc.wait()
    finally:
        if out:
            out.close()


def _dataset_rows(directory: Path, names: list[str]) -> list[str]:
    """One row per complex: its name and a hash of its protein and ligand files (so a changed file is a different row)."""
    rows = []
    for name in names:
        digest = hashlib.sha1()
        for suffix in (".pdb", ".sdf"):
            digest.update((directory / f"{name}{suffix}").read_bytes())
        rows.append(f"{name}:{digest.hexdigest()}")
    return rows


def _preprocessed(split_dir: Path, names: list[str], role: str) -> list[str]:
    """`names` without the complexes that preprocessing skipped (the stems flowr_prep.preprocess recorded as built)."""
    built = flowr_prep.built_stems(split_dir)
    if built is None:  # cannot happen after a successful preprocess; do not end the run over provenance
        print(f"=== [flowr-finetune] no record of which {role} complexes were preprocessed; logging all of them ===",
              file=sys.stderr, flush=True)
        return names
    kept = [name for name in names if name in built]
    if len(kept) < len(names):
        print(f"=== [flowr-finetune] {len(names) - len(kept)} of {len(names)} {role} complexes were skipped in "
              f"preprocessing and are not part of the {role} dataset ===", flush=True)
    return kept


def metrics_at(step: int | None) -> dict[str, float]:
    """Every numeric value logged at `step` (later lines win): what the registered model is labelled with."""
    path = metrics_file()
    found: dict[str, float] = {}
    if step is None or not path.exists():
        return found
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("step") == step:
            found.update({k: v for k, v in record.items() if k not in ("time", "step") and isinstance(v, (int, float))})
    return found


def checkpoint_step(path: str, verdict: dict | None) -> int | None:
    """The training step the chosen checkpoint was saved at, which is where its validation metrics were logged.

    A top-k file says so in its own name (`epoch=E-step=S`). last.ckpt and last-EMA.ckpt hold the callback's most recent
    save, `last_saved_step` in the verdict: the final validation's step only when that validation saved. In Lightning 2.6.0
    a validation that does not enter the top-k saves nothing, so after more than 20 validations (or on an odd epoch count,
    where training ends after the last validation) the final validation's step names a checkpoint that is NOT the one
    shipped, and its score would be attached to the wrong weights. None when the verdict does not say."""
    order = selector._order(path)
    if order:
        return order[1]
    saved = (verdict or {}).get("last_saved_step")
    return saved if isinstance(saved, int) and not isinstance(saved, bool) else None


def run(hp: dict) -> None:
    work = Path(os.environ.get("FLOWR_WORK_DIR", "/tmp/flowr_ft_work"))
    shutil.rmtree(work, ignore_errors=True)  # a reused worker must not train on a previous job's pairs or checkpoints
    stage, data_dir, save_dir = work / "stage", work / "data", work / "flowr_logs"
    for directory in (stage, data_dir, save_dir):
        directory.mkdir(parents=True)

    training_zip = _env("trainingDataFile")
    if not training_zip or not Path(training_zip).is_file():
        raise flowr_prep.FlowrInputError("no training data was uploaded. Upload a zip of paired .pdb and .sdf files.")

    flowr_prep.unzip_safe(training_zip, stage)
    stems = flowr_prep.pair_complexes(stage)
    n_pairs = len(stems)
    print(f"=== [flowr-finetune] {n_pairs} paired complexes staged ===", flush=True)
    flowr_prep.strip_hydrogens(stage)
    metadata = _env("metadataFile")
    if metadata and Path(metadata).is_file():
        print("=== [flowr-finetune] merging affinity metadata from metadata.csv into SDF tags ===", flush=True)
        flowr_prep.check_unique_stems(stems)
        flowr_prep.merge_metadata(metadata, stage)
    _, _, train_names, val_names = flowr_prep.split_complexes(stems, data_dir)

    cutoff_txt = float(_env("pocketCutoff") or 8.0)  # the built-in defaults differ inside one script: 8.0 here, 7.0 below
    cutoff_preprocess = float(_env("pocketCutoff") or 7.0)
    for split in ("train", "val"):
        flowr_prep.pocket_sidecars(data_dir / split, cutoff_txt)
    env = _flowr_env(work)

    def preprocess(split: str) -> int:
        return _run([sys.executable, str(APP / "flowr_prep.py"), "preprocess", str(data_dir / split), str(data_dir), split,
                     str(cutoff_preprocess)], env)

    def preprocess_splits() -> list[str]:
        """Preprocess train then val; the splits that built nothing (a failure of any other kind ends the run)."""
        empty = []
        for split in ("train", "val"):
            rc = preprocess(split)
            if rc == flowr_prep.NO_SYSTEMS_RC:
                empty.append(split)
            elif rc != 0:
                raise flowr_prep.FlowrInputError(f"preprocessing the {split} split failed (rc={rc}); see the messages above.")
        return empty

    empty = preprocess_splits()
    if len(empty) == 1:  # the split is fixed by file order: one that every skip emptied gets a complex of the other split
        train_names, val_names = flowr_prep.rebalance_empty_split(data_dir, train_names, val_names, empty[0])
        empty = preprocess_splits()
    if empty:
        raise flowr_prep.FlowrInputError(
            f"preprocessing built no system for the {' and '.join(empty)} split; see the messages above.")
    # build_dm requires train.smol, val.smol AND test.smol; only train and val are built, so val is copied as test.
    shutil.copy(data_dir / "val.smol", data_dir / "test.smol")
    flowr_prep.data_statistics(data_dir)

    # Datasets: the exact files each split was written from, for the complexes that survived preprocessing (flowr skips
    # one it cannot process and trains on the rest, so the .smol files hold fewer than were split).
    train_kept = _preprocessed(data_dir / "train", train_names, "train")
    val_kept = _preprocessed(data_dir / "val", val_names, "validation")
    tm_track.log_dataset_safe(_dataset_rows(data_dir / "train", train_kept), "train", name="train complexes")
    tm_track.log_dataset_safe(_dataset_rows(data_dir / "val", val_kept), "validation",
                              name="validation complexes (last by name)")

    tm.base_model("FLOWR.root")  # BASE_CKPT (flowr_root.ckpt) is the only checkpoint in the image, LoRA or full
    log = work / "finetune.log"
    rc = _run([sys.executable, "-m", "flowr.finetune", *train_args(hp, data_dir, save_dir)], env, log=log)
    if rc != 0:
        text = log.read_text(errors="replace")
        if re.search(r"CUDA out of memory|OutOfMemoryError", text):
            raise RuntimeError(f"CUDA out of memory: FLOWR training ran out of GPU memory (rc={rc}). Lower the batch cost.")
        raise RuntimeError(f"flowr.finetune failed (rc={rc}); see the log above.")

    # 3. The built-in selector decides which checkpoint ships; one checkpoint is registered.
    path, how = selector.select_checkpoint(str(save_dir))
    if not path or not Path(path).is_file():
        raise RuntimeError(f"flowr.finetune finished without saving a .ckpt under {save_dir}")
    verdict, _ = selector._read_verdict(str(save_dir))
    step = checkpoint_step(path, verdict)
    metrics = metrics_at(step)
    meta = {"tool": TOOL, "format": 1, "baseModel": "flowr", "finetuneMode": str(hp["finetuneMode"]), "epochs": int(hp["epochs"]),
            "lr": float(hp["lr"]), "batchCost": int(hp["batchCost"]), "loraRank": int(hp["loraRank"]),
            "loraAlpha": int(hp["loraAlpha"]), "numPairs": n_pairs, "selected": how, "sourceCheckpoint": Path(path).name}
    tm_track.save_checkpoint(step if step is not None else 0, metrics,
                             lambda dest: shutil.copyfile(path, Path(dest) / MODEL_FILENAME), sidecar=meta)
    if OBJECTIVE[0] in metrics:
        tm_track.log_final({OBJECTIVE[0]: metrics[OBJECTIVE[0]]}, best_step=step)
    print(f"=== [flowr-finetune] registered {Path(path).name} ({how}) at step {step}; "
          f"{OBJECTIVE[0]}={metrics.get(OBJECTIVE[0])} ===", flush=True)
    (Path(tm.run_dir()) / "finetune.log").write_text("\n".join(log.read_text(errors="replace").splitlines()[-200:]) + "\n")
    shutil.rmtree(work / "mlruns", ignore_errors=True)


if __name__ == "__main__":
    main()
