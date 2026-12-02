"""Fake flowr.data.preprocess_pdbs: process_complex returns a record, save_systems_ writes <split>.smol."""
import json
from pathlib import Path


def process_complex(**kwargs):
    assert Path(kwargs["txt_path"]).is_file(), "the pocket sidecar must exist"
    assert kwargs["affinity"] == {} and kwargs["cut_pocket"] is True
    return {"pdb": kwargs["pdb_path"], "split": kwargs["split"], "cutoff": kwargs["pocket_cutoff"]}


def save_systems_(args, systems, split):
    Path(args.save_path, f"{split}.smol").write_text(json.dumps(systems))
