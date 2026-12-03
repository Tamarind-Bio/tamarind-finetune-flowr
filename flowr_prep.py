"""Training-data preparation for FLOWR.root finetuning, ported from the built-in tool.

Ported from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8, tool_scripts/run-flowr-finetune.sh steps 1 to 5
(the bash wrapper and the python heredocs it embeds): unzip with a traversal check, pair PDB and SDF files by stem, strip
hydrogens from the proteins, merge an optional metadata CSV into SDF tags, a deterministic 90/10 split, pocket-residue
sidecars, preprocessing to .smol, and the data-statistics files. Behaviour, messages and defaults are the built-in tool's.

The steps that need RDKit, Biopython or flowr (merge_metadata, pocket_sidecars, preprocess) import them lazily and run
inside the flowr conda environment; `python flowr_prep.py <step> ...` runs one of them as a process (what train.py does,
from /opt/flowr_root with PYTHONPATH set, as the wrapper did).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

FLOWR_ROOT = os.environ.get("FLOWR_ROOT", "/opt/flowr_root")
#: Written by `preprocess` into the split's directory (flowr never reads it): the stems that went into the .smol.
BUILT_FILENAME = "preprocessed_stems.json"


class FlowrInputError(ValueError):
    """A user input the tool cannot train on; the message is shown as is."""


class NoSystemsError(FlowrInputError):
    """No complex of a split could be preprocessed (every one was skipped or none had a pocket sidecar)."""


#: Exit status of `flowr_prep.py preprocess` for NoSystemsError, so train.py can tell it from a failure.
NO_SYSTEMS_RC = 3


# ------------------------------------------------------------------------------------------------ 1. unzip


def unzip_safe(zip_path: str | Path, stage: str | Path) -> None:
    """Extract into `stage`, refusing absolute paths, drive letters and any member that escapes it."""
    stage = Path(os.path.abspath(stage))
    stage.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                name = member.filename
                if not name or name.startswith(("/", "\\")) or ":" in name.split("/", 1)[0]:
                    raise ValueError(f"unsafe zip entry (absolute path): {name!r}")
                dst = os.path.normpath(os.path.join(stage, name))
                if not (dst == str(stage) or dst.startswith(str(stage) + os.sep)):
                    raise ValueError(f"unsafe zip entry (traversal): {name!r}")
            archive.extractall(stage)
    except Exception as exc:  # noqa: BLE001 - every failure here is the upload's
        raise FlowrInputError(f"could not unzip: {type(exc).__name__}: {exc}") from None
    # Flatten one level if the zip holds a single top-level directory (the common shape).
    inner = [p for p in stage.iterdir() if p.is_dir()]
    if len(inner) == 1 and not list(stage.glob("*.pdb")):
        for child in list(inner[0].iterdir()):
            shutil.move(str(child), str(stage / child.name))
        try:
            inner[0].rmdir()
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------ 2. pairs


def pair_complexes(stage: str | Path) -> list[Path]:
    """Stems (`dir/stem`, no extension) with both a .pdb and an .sdf, found up to 3 levels down, case-insensitively.
    Both files are renamed to lower-case extensions so the rest of the pipeline can assume them."""
    stage = Path(stage)
    pdbs = sorted(
        p for p in stage.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdb" and len(p.relative_to(stage).parts) <= 3
    )
    stems: list[Path] = []
    for pdb in pdbs:
        stem, directory = pdb.stem, pdb.parent
        sdf = next((c for c in sorted(directory.iterdir()) if c.is_file() and c.name.lower() == f"{stem.lower()}.sdf"), None)
        if sdf is None:
            continue
        lc_pdb, lc_sdf = directory / f"{stem}.pdb", directory / f"{stem}.sdf"
        if pdb != lc_pdb:
            pdb.rename(lc_pdb)
        if sdf != lc_sdf:
            sdf.rename(lc_sdf)
        stems.append(directory / stem)
    if len(stems) < 4:
        raise FlowrInputError(
            f"need at least 4 paired PDB+SDF complexes, found {len(stems)}. "
            "Each pair must share a filename stem: 1abc.pdb + 1abc.sdf.")
    return stems


# ------------------------------------------------------------------------------------------------ 2a. hydrogens


def _is_h(line: str) -> bool:
    element = line[76:78].strip()
    if element:
        return element in ("H", "D")
    # Atom-name fallback (see the built-in wrapper): 4-character names of 1-letter elements fill all four columns
    # (HH11, HE21); old-style hydrogens put a digit at column 13 (1HB1); right-justified 1-letter names at column 14.
    if len(line) < 16:
        return False
    c12, c13, c14, c15 = line[12], line[13], line[14], line[15]
    if c12.isalpha() and c13 != " " and c14 != " " and c15 != " ":
        return c12 in ("H", "D")
    if c12.isalpha() and c13.isalpha():
        return False
    return c13 in ("H", "D")


def strip_hydrogens(stage: str | Path) -> int:
    """Drop H/D atoms from every protein PDB (FLOWR re-adds hydrogens itself and rejects input that has them)."""
    total = 0
    for pdb in Path(stage).rglob("*.pdb"):
        kept, dropped = [], 0
        try:
            lines = pdb.read_text().splitlines(keepends=True)
        except UnicodeDecodeError as exc:  # the built-in's bare read_text crashed the run on a file like this
            print(f"skip {pdb.stem}: PDB is not readable as UTF-8 text ({exc.reason}); left as uploaded", file=sys.stderr)
            continue
        for line in lines:
            if line.startswith(("ATOM  ", "HETATM")) and _is_h(line):
                dropped += 1
                continue
            kept.append(line)
        if dropped:
            pdb.write_text("".join(kept))
            total += dropped
    if total:
        print(f"=== [flowr-finetune] stripped {total} hydrogen atoms across protein PDBs ===", flush=True)
    return total


# ------------------------------------------------------------------------------------------------ 2b. metadata


def check_unique_stems(stems: list[Path]) -> None:
    """metadata.csv is keyed by stem: duplicated stems would receive one label."""
    seen: set[str] = set()
    for stem in stems:
        base = stem.name
        if base in seen:
            raise FlowrInputError(
                f"duplicate stem '{base}' in the training zip AND metadata.csv is present. metadata.csv is keyed by "
                "stem, so both would receive the same label. Rename the files to make each stem unique, or drop "
                "metadata.csv and put labels in the SDFs.")
        seen.add(base)


def read_sdf(sdf: str | Path) -> list:
    """Every record of an SDF as an RDKit mol, None for a record RDKit cannot parse (no sanitising, hydrogens kept).
    A file with no record at all gives [None] for recordless text but an OSError from RDKit for a zero-byte file, and
    `supplier[0]` raises IndexError on both: here either is a list whose first item is not a molecule ([] or [None])."""
    from rdkit import Chem

    try:
        return list(Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=False))
    except OSError:
        return []


def first_molecule(sdf: str | Path):
    """The SDF's first record as an RDKit mol, or None when the file is empty or its first record is unparsable."""
    mols = read_sdf(sdf)
    return mols[0] if mols else None


def merge_metadata(meta_csv: str | Path, stage: str | Path) -> int:
    """Write system_id + pic50/pki/pkd/pec50 columns into the matching SDFs as tags (RDKit). Returns the files patched."""
    from rdkit import Chem

    by_id: dict[str, dict[str, str]] = {}
    with open(meta_csv) as handle:
        reader = csv.DictReader(handle)
        fields = {(h or "").strip().lower(): h for h in (reader.fieldnames or [])}
        id_key = fields.get("system_id") or fields.get("id") or fields.get("stem")
        if not id_key:
            raise FlowrInputError("metadata.csv missing 'system_id' column (or 'id'/'stem')")
        label_keys = {k: fields[k] for k in ("pic50", "pki", "pkd", "pec50") if k in fields}
        for row in reader:
            sid = (row.get(id_key) or "").strip()
            if sid:
                by_id[sid] = {k: (row.get(orig) or "").strip() for k, orig in label_keys.items() if row.get(orig)}
    touched = 0
    for sdf in Path(stage).rglob("*.sdf"):
        labels = by_id.get(sdf.stem)
        if not labels:
            continue
        mols = read_sdf(sdf)
        if not mols or mols[0] is None:
            print(f"skip {sdf.stem}: SDF empty or unparsable", file=sys.stderr)
            continue
        writer = Chem.SDWriter(str(sdf))
        for mol in mols:
            if mol is None:
                continue
            for tag, value in labels.items():
                mol.SetProp(tag, value)
            writer.write(mol)
        writer.close()
        touched += 1
    print(f"patched {touched} SDF(s) with metadata.csv labels", flush=True)
    return touched


# ------------------------------------------------------------------------------------------------ 3. split


def split_complexes(stems: list[Path], data_dir: str | Path) -> tuple[int, int, list[str], list[str]]:
    """Deterministic 90/10 split in sorted order (the LAST files are validation, at least one); copies each pair into
    data_dir/train or data_dir/val. Duplicate base names get -1, -2 ... suffixes. Returns (n_train, n_val, train, val)."""
    data_dir = Path(data_dir)
    (data_dir / "train").mkdir(parents=True, exist_ok=True)
    (data_dir / "val").mkdir(parents=True, exist_ok=True)
    n_pairs = len(stems)
    n_val = max(1, n_pairs // 10)
    n_train = n_pairs - n_val
    # Every name is allocated against ALL names taken so far, raw stems included: a stem that is itself called "x-1" must not
    # be overwritten by the second "x".
    taken = {stem.name for stem in stems}
    next_suffix: dict[str, int] = {}  # where each raw name's search for a free "-<n>" resumes
    train_names: list[str] = []
    val_names: list[str] = []
    allocated: set[str] = set()
    for i, stem in enumerate(stems):
        base = raw = stem.name
        if raw in allocated:
            suffix = next_suffix.get(raw, 1)
            while f"{raw}-{suffix}" in allocated or f"{raw}-{suffix}" in taken:
                suffix += 1
            base = f"{raw}-{suffix}"
            next_suffix[raw] = suffix + 1
        allocated.add(base)
        target = "train" if i < n_train else "val"
        shutil.copy(f"{stem}.pdb", data_dir / target / f"{base}.pdb")
        shutil.copy(f"{stem}.sdf", data_dir / target / f"{base}.sdf")
        (train_names if target == "train" else val_names).append(base)
    print(f"=== [flowr-finetune] split: {n_train} train / {n_val} val ===", flush=True)
    return n_train, n_val, train_names, val_names


# ------------------------------------------------------------------------------------------------ 3b. pocket residues


def _pocket_residue_ids(pdb: Path, sdf: Path, parser, cutoff: float) -> tuple[list[int], str]:
    """(residue numbers within `cutoff` A of any ligand atom, "") or ([], why this pair has none). Raises on a file that
    cannot be read."""
    import numpy as np

    mol = first_molecule(sdf)
    if mol is None:
        return [], "SDF empty or unparsable"
    if not mol.GetNumAtoms() or not mol.GetNumConformers():
        return [], "SDF ligand has no atoms or no 3D coordinates"
    conf = mol.GetConformer()
    lig_xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                        for i in range(mol.GetNumAtoms())])
    struct = parser.get_structure(pdb.stem, str(pdb))
    ids = []
    for res in struct.get_residues():
        for atom in res:
            if np.linalg.norm(atom.coord - lig_xyz, axis=1).min() <= cutoff:
                ids.append(res.id[1])
                break
    ids = sorted(set(ids))
    return ids, ("" if ids else "no residues within cutoff")


def pocket_sidecars(split_dir: str | Path, cutoff: float) -> None:
    """Write <stem>.txt (one residue number per line within `cutoff` A of any ligand atom): flowr's preprocessing derives
    its pair list from these files. A pair that cannot give one (empty or unparsable SDF, a ligand without atoms or
    coordinates, a PDB Biopython cannot read) is skipped with a message and the others go on, as preprocess does for a
    complex it cannot process; the built-in's step crashed the job on those."""
    from Bio.PDB import PDBParser

    split_dir = Path(split_dir)
    parser = PDBParser(QUIET=True)
    for pdb in sorted(split_dir.glob("*.pdb")):
        stem = pdb.stem
        sdf, txt = split_dir / f"{stem}.sdf", split_dir / f"{stem}.txt"
        if not sdf.exists() or txt.exists():
            continue
        try:
            ids, why = _pocket_residue_ids(pdb, sdf, parser, cutoff)
        except Exception as exc:  # noqa: BLE001 - one malformed pair must not end the run
            ids, why = [], f"{type(exc).__name__}: {exc}"
        if not ids:
            print(f"skip {stem}: {why}", file=sys.stderr)
            continue
        txt.write_text("\n".join(str(i) for i in ids) + "\n")


def rebalance_empty_split(data_dir: str | Path, train_names: list[str], val_names: list[str],
                          empty: str) -> tuple[list[str], list[str]]:
    """Give the split `empty` ("train" or "val"), which preprocessing could build nothing from, one complex of the other
    split that it did build. Returns the updated name lists; the caller preprocesses both splits again.

    The 90/10 split is fixed by file order before anything is read, so with 5 to 19 pairs the single validation complex
    (or, with few pairs, every training complex) can be one that is skipped, in the pocket step or in flowr's own
    preprocessing; the built-in's `assert systems` then ended the run with usable complexes left over
    (run-flowr-finetune.sh:343). Only an EMPTY split is repaired, so a run the built-in finished keeps its split: the last
    built training complex becomes the validation one (the last files validate), or the first built validation complex
    becomes the training one."""
    data_dir = Path(data_dir)
    donor = "train" if empty == "val" else "val"
    built = built_stems(data_dir / donor) or set()
    usable = [n for n in (train_names if donor == "train" else val_names) if n in built]
    if len(usable) < 2:
        raise FlowrInputError(
            f"no complex of the {empty} split could be processed, and the {donor} split has only {len(usable)} that could "
            "(the messages above say why the others were skipped); FLOWR needs at least one complex to train on and one "
            "to validate on.")
    moved = usable[-1] if empty == "val" else usable[0]
    for suffix in ("pdb", "sdf", "txt"):
        shutil.move(str(data_dir / donor / f"{moved}.{suffix}"), str(data_dir / empty / f"{moved}.{suffix}"))
    print(f"=== [flowr-finetune] no complex of the {empty} split could be processed (skipped above); "
          f"moved {moved} from {donor} to {empty} ===", flush=True)
    if empty == "val":
        return [n for n in train_names if n != moved], [moved, *val_names]
    return [*train_names, moved], [n for n in val_names if n != moved]


# ------------------------------------------------------------------------------------------------ 4. .smol


def preprocess(split_dir: str | Path, save_dir: str | Path, split: str, cutoff: float) -> None:
    """flowr's process_complex over each pair, saved as <save_dir>/<split>.smol. The upstream __main__ of
    flowr.data.preprocess_pdbs passes a wrong keyword, so process_complex is called directly (as the wrapper did)."""
    from flowr.data.preprocess_pdbs import process_complex, save_systems_

    split_dir, save_dir = Path(split_dir), Path(save_dir)
    systems = []
    built: list[str] = []
    for txt in sorted(split_dir.glob("*.txt")):
        stem = txt.stem
        pdb, sdf = split_dir / f"{stem}.pdb", split_dir / f"{stem}.sdf"
        if not (pdb.exists() and sdf.exists()):
            print(f"skip {stem}: missing pair", file=sys.stderr)
            continue
        try:
            # affinity={} per call: process_complex has a mutable default dict it fills from the SDF pIC50/pKi/pKd/pEC50
            # tags, so successive calls would otherwise share it.
            system = process_complex(
                pdb_path=str(pdb), ligand_sdf_path=str(sdf), txt_path=str(txt), add_bonds_to_protein=True,
                add_hs_to_protein=True, remove_hs=True, pocket_cutoff=cutoff, cut_pocket=True,
                compute_interactions=False, affinity={}, split=split)
            if system is not None:
                systems.append(system)
                built.append(stem)
        except Exception as exc:  # noqa: BLE001 - one bad complex must not end the run
            print(f"skip {stem}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if not systems:
        raise NoSystemsError(f"no systems built for split={split}: none of the complexes could be processed")

    class _Args:
        save_path = str(save_dir)

    save_systems_(_Args(), systems, split)
    # Which complexes the .smol holds (the ones skipped above are not in it): the run's dataset records read this.
    (split_dir / BUILT_FILENAME).write_text(json.dumps(built))


def built_stems(split_dir: str | Path) -> set[str] | None:
    """The stems `preprocess` built into the split's .smol, or None when it left no record."""
    try:
        return set(json.loads((Path(split_dir) / BUILT_FILENAME).read_text()))
    except (OSError, ValueError):
        return None


def data_statistics(data_dir: str | Path) -> None:
    """build_dm needs train/val/test statistics under data_dir/processed: generate them on train and mirror them as val
    and test (the base checkpoint's dataset priors dominate for small finetuning sets)."""
    data_dir = Path(data_dir)
    for state in ("train", "val", "test"):
        subprocess.run(
            [sys.executable, "-m", "flowr.data.preprocess_data.create_data_statistics", "--data_path", str(data_dir),
             "--state", "train", "--from_smol", "--remove_hs"], check=True, cwd=FLOWR_ROOT)
        if state != "train":
            for suffix in ("pt", "pickle", "npy"):
                for path in (data_dir / "processed").glob(f"train_*.{suffix}"):
                    shutil.copy(path, data_dir / "processed" / path.name.replace("train_", f"{state}_", 1))


def main(argv: list[str]) -> int:
    step, args = argv[0], argv[1:]
    try:
        if step == "merge-metadata":
            merge_metadata(args[0], args[1])
        elif step == "pocket-sidecars":
            pocket_sidecars(args[0], float(args[1]))
        elif step == "preprocess":
            preprocess(args[0], args[1], args[2], float(args[3]))
        else:
            print(f"unknown step {step!r}", file=sys.stderr)
            return 2
    except NoSystemsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return NO_SYSTEMS_RC
    except FlowrInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
