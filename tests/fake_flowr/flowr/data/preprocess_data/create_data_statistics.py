"""Fake `python -m flowr.data.preprocess_data.create_data_statistics`: writes train_* statistics files."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--data_path")
parser.add_argument("--state")
parser.add_argument("--from_smol", action="store_true")
parser.add_argument("--remove_hs", action="store_true")
args = parser.parse_args()
assert (Path(args.data_path) / "train.smol").is_file()
processed = Path(args.data_path) / "processed"
processed.mkdir(exist_ok=True)
for name in ("train_atom_types.npy", "train_stats.pt", "train_meta.pickle"):
    (processed / name).write_text("stats")
