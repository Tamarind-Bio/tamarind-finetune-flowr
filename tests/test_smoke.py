"""CPU smoke of the REAL train.py, predictor.py, flowr_prep.py, flowr_tracking.py and the selector against a stand-in for
upstream's FLOWR.root (tests/fake_flowr: flowr.finetune, flowr.data.*, flowr.gen.generate_from_pdb,
flowr.predict.predict_from_pdb). The real model needs a 677 MB checkpoint and a GPU, so what is stubbed is exactly: the
upstream trainer and generators and flowr's own preprocessing functions. Everything else runs for real, including RDKit
and Biopython (pocket sidecars, SDF tag merging, predictions.csv, docked complexes). Fixtures are built here.
"""

import csv
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake_flowr"
sys.path.insert(0, str(ROOT))
pytest.importorskip("rdkit")
pytest.importorskip("Bio")

SDF = """{name}
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
{x:10.4f}{y:10.4f}{z:10.4f} C   0  0  0  0  0  0  0  0  0  0  0  0
{x2:10.4f}{y:10.4f}{z:10.4f} C   0  0  0  0  0  0  0  0  0  0  0  0
{x2:10.4f}{y2:10.4f}{z:10.4f} O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
$$$$
"""


def pdb_text(with_hydrogens: bool = True) -> str:
    lines = []
    serial = 1
    for resi in range(1, 7):
        for name, element, dx in (("N", "N", 0.0), ("CA", "C", 1.4), ("C", "C", 2.6)):
            lines.append(f"ATOM  {serial:5d} {name:<4s} ALA A{resi:4d}    {resi * 3.8 + dx:8.3f}{0.0:8.3f}{0.0:8.3f}"
                         f"  1.00 10.00          {element:>2s}\n")
            serial += 1
        if with_hydrogens:
            lines.append(f"ATOM  {serial:5d} {'H':<4s} ALA A{resi:4d}    {resi * 3.8:8.3f}{1.0:8.3f}{0.0:8.3f}"
                         f"  1.00 10.00           H\n")
            serial += 1
    return "".join(lines) + "END\n"


def sdf_text(name: str, offset: float = 0.0) -> str:
    return SDF.format(name=name, x=8.0 + offset, x2=9.5 + offset, y=1.5, y2=2.7, z=0.0)


def make_zip(path: Path, n_pairs: int, upper: bool = False, empty_sdf: tuple[str, ...] = ()) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for i in range(n_pairs):
            stem = f"cpx{i:02d}"
            archive.writestr(f"data/{stem}.{'PDB' if upper and i == 0 else 'pdb'}", pdb_text())
            archive.writestr(f"data/{stem}.{'SDF' if upper and i == 0 else 'sdf'}",
                             "" if stem in empty_sdf else sdf_text(stem, i * 0.01))
    return path


def _run(cmd, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=ROOT, **kwargs)


@pytest.fixture
def env(tmp_path):
    base = tmp_path / "weights"
    base.mkdir()
    (base / "flowr_root.ckpt").write_text("base weights")
    return {
        **os.environ,
        "FLOWR_ROOT": str(FAKE),
        "FLOWR_BASE_CKPT": str(base / "flowr_root.ckpt"),
        "FLOWR_WORK_DIR": str(tmp_path / "work"),
        "TAMARIND_HYPERPARAMETERS": "",
        "FAKE_FLOWR_RECORD": str(tmp_path / "record.json"),
    }


def train(tmp_path: Path, env: dict, n_pairs: int = 12, empty_sdf: tuple[str, ...] = (), **settings) -> subprocess.CompletedProcess:
    run_env = {**env, "TAMARIND_RUN_DIR": str(tmp_path / "run"),
               "trainingDataFile": str(make_zip(tmp_path / "train.zip", n_pairs, upper=True, empty_sdf=empty_sdf)),
               "epochs": "6", **{k: str(v) for k, v in settings.items()}}
    return _run([sys.executable, "train.py"], env=run_env)


def registered_record(run_dir: Path) -> dict:
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    live = [r for r in records if (run_dir / r["path"]).is_dir() and any((run_dir / r["path"]).iterdir())]
    assert len(live) == 1, "exactly one checkpoint is registered"
    return live[0]


def registered(run_dir: Path) -> Path:
    return run_dir / registered_record(run_dir)["path"]


def test_config_defaults_match_the_declared_defaults():
    import train as train_module

    hyperparameters = json.loads((ROOT / "config.json").read_text())["finetune"]["hyperparameters"]
    assert {k: v["default"] for k, v in hyperparameters.items()} == train_module.DEFAULTS


@pytest.mark.parametrize(("scored", "scores", "extra", "expect_how", "expect_file", "expect_step", "expect_score"), [
    # validations at epochs 2, 4, 6 (steps 6, 12, 18) score `scores`
    # too few validation complexes: the selector ships the last
    ("5", "0.40,0.90,0.50", {}, "last-fallback", "ema epoch=6-step=18", 18, 0.50),
    # clear winner over the last with 100 complexes: the best EMA ships
    ("100", "0.40,0.90,0.50", {}, "best", "ema epoch=4-step=12", 12, 0.90),
    # the final validation (step 18, score 0.50) saved nothing, so last holds the step-12 weights: it carries THEIR score
    ("5", "0.40,0.60,0.50", {"FAKE_FLOWR_FINAL_NOT_SAVED": "1"}, "last-fallback", "ema epoch=4-step=12", 12, 0.60),
])
def test_training_registers_the_selectors_checkpoint_and_reports(
        tmp_path, env, scored, scores, extra, expect_how, expect_file, expect_step, expect_score):
    done = train(tmp_path, {**env, "FAKE_FLOWR_VAL_SCORED": scored, "FAKE_FLOWR_SCORES": scores, **extra},
                 finetuneMode="lora")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    run_dir = tmp_path / "run"
    check = _run([sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/pb_validity:max",
                  "--require-file", "tamarind_sidecar.json", "--require-file", "model.ckpt"])
    assert check.returncode == 0, check.stdout + check.stderr

    weights = registered(run_dir)
    sidecar = json.loads((weights / "tamarind_sidecar.json").read_text())
    assert sidecar["selected"] == expect_how and sidecar["numPairs"] == 12 and sidecar["finetuneMode"] == "lora"
    assert (weights / "model.ckpt").read_text() == expect_file

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {key for record in metrics for key in record}
    assert {"train/loss", "train/coord_loss", "train/lr", "val/pb_validity", "val/sa", "epoch"} <= names
    assert any(r.get("step") == expect_step and "val/pb_validity" in r for r in metrics), \
        "the registered step carries the validation score"
    record = registered_record(run_dir)
    assert record["step"] == expect_step, "the model is registered at the step its weights were saved"
    assert record["metrics"]["val/pb_validity"] == pytest.approx(expect_score), "...with the score of THOSE weights"
    roles = {json.loads(line)["role"]: json.loads(line)["rows"] for line in (run_dir / "datasets.jsonl").read_text().splitlines()}
    assert roles == {"train": 11, "validation": 1}

    argv = json.loads(Path(env["FAKE_FLOWR_RECORD"]).read_text())
    assert "--lora_finetuning" in argv and argv[argv.index("--lora_rank") + 1] == "16"
    assert argv[argv.index("--run_name") + 1] == "user-finetune"


def test_datasets_list_only_the_complexes_that_survive_preprocessing(tmp_path, env):
    """flowr skips a complex whose preprocessing returns None or raises and trains on the rest, so the datasets the run
    reports (a fingerprint and a count of the rows) must leave it out. 25 pairs: val = cpx23, cpx24; one of each skip in
    train (cpx03 None, cpx05 raises) and one in val (cpx24)."""
    skips = {"FAKE_FLOWR_SKIP_NONE": "cpx03,cpx24", "FAKE_FLOWR_SKIP_RAISE": "cpx05"}
    done = train(tmp_path, {**env, **skips}, n_pairs=25)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    roles = {json.loads(line)["role"]: json.loads(line)["rows"]
             for line in (tmp_path / "run" / "datasets.jsonl").read_text().splitlines()}
    assert roles == {"train": 23 - 2, "validation": 2 - 1}
    assert "2 of 23 train complexes were skipped" in done.stdout

    import train as train_module

    kept = [f"cpx{i:02d}" for i in range(23) if i not in (3, 5)]
    split_dir = tmp_path / "work" / "data" / "train"
    assert train_module._preprocessed(split_dir, [f"cpx{i:02d}" for i in range(23)], "train") == kept


def test_full_finetune_has_no_lora_flags_and_pairs_are_checked(tmp_path, env):
    done = train(tmp_path, env, finetuneMode="base")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "--lora_finetuning" not in json.loads(Path(env["FAKE_FLOWR_RECORD"]).read_text())
    (tmp_path / "s").mkdir()
    short = train(tmp_path / "s", env, n_pairs=3)
    assert short.returncode == 2 and "need at least 4 paired" in short.stderr


def test_metadata_labels_are_merged_into_the_sdf_tags(tmp_path):
    import flowr_prep

    stage = tmp_path / "stage"
    flowr_prep.unzip_safe(make_zip(tmp_path / "z.zip", 4), stage)
    stems = flowr_prep.pair_complexes(stage)
    meta = tmp_path / "meta.csv"
    with open(meta, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["system_id", "pIC50", "pKi"])
        writer.writerow(["cpx01", "7.5", "6.5"])
    flowr_prep.check_unique_stems(stems)
    assert flowr_prep.merge_metadata(meta, stage) == 1
    text = (stage / "cpx01.sdf").read_text()
    assert "<pic50>" in text and "7.5" in text and "<pki>" in text


@pytest.mark.parametrize("content", ["", "\n", "not an sdf\n$$$$\n"], ids=["zero-byte", "blank", "no-record"])
def test_a_pair_with_an_empty_or_recordless_sdf_is_skipped_not_fatal(tmp_path, capsys, content):
    """RDKit raises OSError on a zero-byte SDF and IndexError on supplier[0] of a recordless one. The built-in's pocket step
    crashed on both (the wrapper runs under set -e); like an unparsable SDF, the pair is skipped with a message that names
    it, in the metadata merge and the pocket step alike, and the other pairs go on."""
    import flowr_prep

    stage = tmp_path / "stage"
    flowr_prep.unzip_safe(make_zip(tmp_path / "z.zip", 4), stage)
    (stage / "cpx01.sdf").write_text(content)
    meta = tmp_path / "meta.csv"
    meta.write_text("system_id,pIC50\ncpx01,7.5\ncpx02,6.5\n")
    assert flowr_prep.merge_metadata(meta, stage) == 1, "only cpx02 is patched"
    flowr_prep.pocket_sidecars(stage, 8.0)
    assert sorted(p.stem for p in stage.glob("*.txt")) == ["cpx00", "cpx02", "cpx03"]
    assert capsys.readouterr().err.count("skip cpx01: SDF empty or unparsable") == 2
    assert (stage / "cpx01.sdf").read_text() == content, "the skipped file is left as uploaded"


@pytest.mark.parametrize(("empty_sdf", "extra_env", "val_sidecars"), [
    (("cpx11",), {}, ["cpx10"]),  # an empty SDF: the pocket step skips it, so it never gets a sidecar
    ((), {"FAKE_FLOWR_SKIP_NONE": "cpx11"}, ["cpx10", "cpx11"]),  # flowr's preprocessing returns None for it
    ((), {"FAKE_FLOWR_SKIP_RAISE": "cpx11"}, ["cpx10", "cpx11"]),  # ... or raises
], ids=["pocket-step", "process_complex-none", "process_complex-raises"])
def test_an_unusable_last_pair_does_not_leave_the_validation_split_empty(tmp_path, env, empty_sdf, extra_env, val_sidecars):
    """12 pairs validate on cpx11 alone. Once it is skipped no complex is left to validate on, and the built-in's
    `assert systems` ended the run with eleven usable complexes. The last complex built from the training split validates."""
    done = train(tmp_path, {**env, **extra_env}, n_pairs=12, empty_sdf=empty_sdf)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "moved cpx10 from train to val" in done.stdout
    roles = {json.loads(line)["role"]: json.loads(line)["rows"]
             for line in (tmp_path / "run" / "datasets.jsonl").read_text().splitlines()}
    assert roles == {"train": 10, "validation": 1}, "cpx11 is in neither dataset; cpx10 moved to validation"
    assert sorted(p.stem for p in (tmp_path / "work" / "data" / "val").glob("*.txt")) == val_sidecars


@pytest.mark.parametrize(("empty", "val_names", "built", "expect"), [
    # val built nothing: the last built training complex validates; d (skipped) stays listed
    ("val", ["d"], "abc", (["a", "b"], ["c", "d"])),
    # c (last in train) was skipped too, so b moves, not c
    ("val", ["d"], "ab", (["a", "c"], ["b", "d"])),
    # train built nothing: the first built validation complex trains
    ("train", ["d", "e"], "de", (["a", "b", "c", "d"], ["e"])),
    # the donor would be left empty
    ("val", ["d"], "a", "has only 1 that could"),
    ("val", ["d"], "", "has only 0 that could"),
], ids=["val-empty", "last-train-skipped", "train-empty", "one-built", "none-built"])
def test_a_split_that_built_nothing_is_given_a_built_complex(tmp_path, empty, val_names, built, expect):
    """`built` are the complexes of the other split that preprocessing built (its preprocessed_stems.json record)."""
    import flowr_prep

    train_names = ["a", "b", "c"]
    donor = "val" if empty == "train" else "train"
    for role, names in (("train", train_names), ("val", val_names)):
        (tmp_path / role).mkdir()
        for name in names:
            for suffix in ("pdb", "sdf", "txt"):
                (tmp_path / role / f"{name}.{suffix}").write_text(name)
    (tmp_path / donor / flowr_prep.BUILT_FILENAME).write_text(json.dumps(list(built)))
    if isinstance(expect, str):
        with pytest.raises(flowr_prep.FlowrInputError, match=expect):
            flowr_prep.rebalance_empty_split(tmp_path, train_names, val_names, empty)
        return
    assert flowr_prep.rebalance_empty_split(tmp_path, train_names, val_names, empty) == expect
    for role, names in zip(("train", "val"), expect):  # the files follow the names
        for name in names:
            assert (tmp_path / role / f"{name}.sdf").is_file()
            assert not (tmp_path / ("val" if role == "train" else "train") / f"{name}.sdf").exists()


ZERO_ATOM_SDF = "zero\n     RDKit          3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n"


@pytest.mark.parametrize(("name", "content"), [
    ("cpx01.sdf", ZERO_ATOM_SDF.encode()),  # a molecule with no atoms: nothing to measure a pocket from
    ("cpx01.pdb", pdb_text().replace("   3.800", " xxxxxxx", 1).encode()),  # Biopython: invalid coordinate
    ("cpx01.pdb", b"REMARK 1 \xc5ngstrom\n" + pdb_text().encode()),  # not UTF-8 (the built-in's read_text raised)
    ("cpx01.pdb", b""),  # Biopython: Empty file
], ids=["ligand-without-atoms", "bad-pdb-coordinate", "pdb-not-utf8", "empty-pdb"])
def test_a_malformed_pair_is_skipped_in_the_pocket_step_not_fatal(tmp_path, capsys, name, content):
    """The built-in's pocket step (under set -e) crashed on a pair like these and so did this port's. Like an unparsable SDF,
    the pair is skipped with a message that names it, and the other pairs go on to preprocessing."""
    import flowr_prep

    stage = tmp_path / "stage"
    flowr_prep.unzip_safe(make_zip(tmp_path / "z.zip", 4), stage)
    (stage / name).write_bytes(content)
    flowr_prep.strip_hydrogens(stage)  # the step before it also reads every PDB
    flowr_prep.pocket_sidecars(stage, 8.0)
    assert sorted(p.stem for p in stage.glob("*.txt")) == ["cpx00", "cpx02", "cpx03"]
    assert "skip cpx01:" in capsys.readouterr().err


def test_hydrogens_are_stripped_and_unsafe_zips_refused(tmp_path):
    import flowr_prep

    stage = tmp_path / "stage"
    flowr_prep.unzip_safe(make_zip(tmp_path / "z.zip", 4), stage)
    assert flowr_prep.strip_hydrogens(stage) == 6 * 4
    assert " H\n" not in (stage / "cpx00.pdb").read_text()
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as archive:
        archive.writestr("../escape.pdb", "x")
    with pytest.raises(flowr_prep.FlowrInputError, match="unsafe zip entry"):
        flowr_prep.unzip_safe(evil, tmp_path / "other")


def test_the_split_is_sorted_and_the_last_files_validate(tmp_path):
    import flowr_prep

    stage = tmp_path / "stage"
    flowr_prep.unzip_safe(make_zip(tmp_path / "z.zip", 25), stage)
    stems = flowr_prep.pair_complexes(stage)
    n_train, n_val, train_names, val_names = flowr_prep.split_complexes(stems, tmp_path / "data")
    assert (n_train, n_val) == (23, 2) and val_names == ["cpx23", "cpx24"] and train_names[0] == "cpx00"


@pytest.mark.parametrize("pairs", [
    (("a", "x"), ("b", "x"), ("c", "x-1"), ("d", "z")),  # review round 7: the second x took the name of the stem called x-1
    (("a", "x-1"), ("b", "x"), ("c", "x"), ("d", "x")),  # the suffixed stem comes first
    (("a", "x"), ("b", "x"), ("c", "x"), ("d", "x")),  # plain duplicates keep their -1, -2 suffixes
])
def test_duplicate_stems_never_overwrite_another_pair(tmp_path, pairs):
    import flowr_prep

    stems = []
    for directory, name in pairs:
        stem = tmp_path / "in" / directory / name
        stem.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{stem}.pdb").write_text(f"{directory}/{name}")
        Path(f"{stem}.sdf").write_text(f"{directory}/{name}")
        stems.append(stem)
    _, _, train_names, val_names = flowr_prep.split_complexes(stems, tmp_path / "data")
    assert len(set(train_names + val_names)) == len(pairs), "two pairs were given the same file name"
    copied = sorted(p.read_text() for p in (tmp_path / "data").rglob("*.pdb"))
    assert copied == sorted(f"{directory}/{name}" for directory, name in pairs), "a copy overwrote another pair"


@pytest.mark.parametrize("value, expected", [(0, "0"), ("0", "0"), (11, "11"), ("11", "11")])
def test_an_explicit_seed_reaches_flowr_including_zero(value, expected):
    """review round 7: a numeric 0 in inputs.json was read as 'no seed' and replaced by a random one."""
    import predictor

    args = predictor.extra_args("sb-ref", {"seed": value}, [])
    assert args[args.index("--seed") + 1] == expected


# ---- the predictor ------------------------------------------------------------------------------------------


def trained(tmp_path: Path, env: dict) -> Path:
    done = train(tmp_path, {**env, "FAKE_FLOWR_VAL_SCORED": "5"})
    assert done.returncode == 0, done.stderr[-2000:]
    return registered(tmp_path / "run")


def predict(tmp_path: Path, env: dict, weights: Path, *inputs: str, extra_env: dict | None = None):
    args = [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:FlowrPredictor",
            "--weights", str(weights), "--out", str(tmp_path / "p.csv")]
    for item in inputs:
        args += ["--input", item]
    run_env = {**env, "TAMARIND_RUN_DIR": str(tmp_path / "predrun"), "FLOWR_WORK_DIR": str(tmp_path / "predwork"),
               "JOB_NAME": "myjob", **(extra_env or {})}
    return _run(args, env=run_env)


def write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    pdb = tmp_path / "p.pdb"
    pdb.write_text(pdb_text(with_hydrogens=False))
    sdf = tmp_path / "ref.sdf"
    sdf.write_text(sdf_text("ref") + sdf_text("second", 0.1))
    return pdb, sdf


def declared_columns() -> list[str]:
    """The predictions.csv columns config.json promises, for every row of every task."""
    block = json.loads((ROOT / "config.json").read_text())["finetune"]["predictor"]["producedOutputs"]
    return [c["name"] for out in block if out["name"] == "predictions" for c in out["columns"]]


def test_generate_sb_ref_writes_rows_and_docked_complexes(tmp_path, env):
    weights = trained(tmp_path, env)
    pdb, sdf = write_inputs(tmp_path)
    done = predict(tmp_path, env, weights, f"pdbFile={pdb}", f"referenceLigandFile={sdf}", "numMolecules=3", "seed=11",
                   "conditionalMode=scaffold_hopping", "filterCondSubstructure=true")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    with open(tmp_path / "p.csv") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert declared_columns() == list(reader.fieldnames), "the declared columns, in the declared order"
    assert len(rows) == 3 and rows[0]["molecule"] == "mol0" and float(rows[1]["pic50"]) == pytest.approx(6.1)
    assert rows[0]["pdb_filepath"] == "myjob_sample_1_DOCKED.pdb"
    out = tmp_path / "predrun"
    assert (out / "myjob_sample_3_DOCKED.pdb").is_file() and list(out.glob("samples_*.sdf"))
    argv = json.loads(Path(env["FAKE_FLOWR_RECORD"]).read_text())
    assert "--scaffold_hopping" in argv and "--filter_cond_substructure" in argv and "--filter_valid_unique" in argv
    assert argv[argv.index("--seed") + 1] == "11" and argv[argv.index("--sample_n_molecules_per_target") + 1] == "3"


def test_affinity_scores_every_ligand_without_docked_files(tmp_path, env):
    weights = trained(tmp_path, env)
    pdb, sdf = write_inputs(tmp_path)
    done = predict(tmp_path, env, weights, f"pdbFile={pdb}", f"referenceLigandFile={sdf}", "flowrTask=affinity")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    with open(tmp_path / "p.csv") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    # no complexes are minted, but the declared pdb_filepath column is still there, blank
    assert declared_columns() == list(reader.fieldnames)
    assert [r["pic50"] for r in rows] == ["7.25", "7.25"] and [r["pdb_filepath"] for r in rows] == ["", ""]
    assert not list((tmp_path / "predrun").glob("*_DOCKED.pdb"))


def test_sb_denovo_builds_a_placeholder_ligand_at_the_prior_center(tmp_path, env):
    weights = trained(tmp_path, env)
    pdb, _ = write_inputs(tmp_path)
    done = predict(tmp_path, env, weights, f"pdbFile={pdb}", "inputType=sb-denovo", "priorCenter=8.0 0.5 0.0",
                   "numMolecules=2", "conditionalMode=scaffold_hopping")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    placeholder = (tmp_path / "predwork" / "inputs" / "prior_center_ligand.sdf").read_text()
    assert "V2000" in placeholder and " 25 24" in placeholder
    argv = json.loads(Path(env["FAKE_FLOWR_RECORD"]).read_text())
    assert argv[argv.index("--ligand_file") + 1].endswith("prior_center_ligand.sdf")
    assert "--scaffold_hopping" not in argv, "sb-denovo forces conditionalMode off"
    (tmp_path / "x").mkdir()
    far = predict(tmp_path / "x", env, weights, f"pdbFile={pdb}", "inputType=sb-denovo", "priorCenter=500 500 500")
    assert far.returncode != 0 and "from the nearest protein atom" in far.stderr


@pytest.mark.parametrize(("inputs", "message"), [
    (["inputType=lb"], "Ligand-only"),
    (["flowrTask=affinity", "inputType=sb-denovo"], "Affinity task requires"),
    (["conditionalMode=substructure_inpainting"], "needs at least one atom"),
])
def test_unsupported_or_incomplete_inputs_are_refused_with_a_message(tmp_path, env, inputs, message):
    weights = trained(tmp_path, env)
    pdb, sdf = write_inputs(tmp_path)
    done = predict(tmp_path, env, weights, f"pdbFile={pdb}", f"referenceLigandFile={sdf}", *inputs)
    assert done.returncode != 0 and message in done.stderr


def test_a_cuda_oom_is_retried_once_at_half_the_batch(tmp_path, env):
    weights = trained(tmp_path, env)
    pdb, sdf = write_inputs(tmp_path)
    done = predict(tmp_path, env, weights, f"pdbFile={pdb}", f"referenceLigandFile={sdf}", "numMolecules=1",
                   extra_env={"FAKE_FLOWR_OOM_ONCE": "1", "FAKE_FLOWR_STATE": str(tmp_path / "oom_marker")})
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "retrying once at batch_cost=10" in done.stdout
    argv = json.loads(Path(env["FAKE_FLOWR_RECORD"]).read_text())
    assert argv[argv.index("--batch_cost") + 1] == "10"


def test_no_valid_molecule_is_reported_as_an_input_problem(tmp_path, env):
    weights = trained(tmp_path, env)
    pdb, sdf = write_inputs(tmp_path)
    done = predict(tmp_path, env, weights, f"pdbFile={pdb}", f"referenceLigandFile={sdf}", "numMolecules=2",
                   extra_env={"FAKE_FLOWR_ZERO_VALID": "1"})
    assert done.returncode != 0 and "found no valid molecule" in done.stderr and "Check the reference ligand file" in done.stderr


# ---- the build patch and the tracking hook ---------------------------------------------------------------------


def test_the_build_patch_fails_loudly_when_an_anchor_is_missing(tmp_path):
    root = tmp_path / "flowr_root"
    (root / "flowr" / "gen").mkdir(parents=True)
    for name in ("scriptutil.py", "finetune.py", "gen/utils.py", "gen/generate_from_pdb.py"):
        (root / "flowr" / name).write_text("print('nothing to patch')\n")
    done = _run([sys.executable, "build_tools/patch_flowr.py", str(root)])
    assert done.returncode != 0 and "patch_flowr:" in done.stderr


def test_tracking_names_and_decimation():
    import flowr_tracking as ft

    assert ft.rename("train-coord-loss") == "train/coord_loss"
    assert ft.rename("val-pb-validity") == "val/pb_validity"
    assert ft.rename("lr-AdamW") == "train/lr" and ft.rename("epoch") is None and ft.rename("hp_metric") is None
