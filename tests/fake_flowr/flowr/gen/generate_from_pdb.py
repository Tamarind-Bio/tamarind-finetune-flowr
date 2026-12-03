"""Fake flowr.gen.generate_from_pdb: writes samples_<target>.sdf with affinity tags."""
import argparse
import json
import os
import sys
from pathlib import Path

BLOCK = """mol{i}
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2000    1.2000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
>  <pic50>
{aff}

>  <pki>
{pki}

$$$$
"""


def main(argv):
    parser = argparse.ArgumentParser()
    for flag in ("--pdb_file", "--ligand_file", "--ckpt_path", "--save_dir", "--sample_n_molecules_per_target",
                 "--batch_cost", "--seed", "--pocket_cutoff"):
        parser.add_argument(flag)
    args, _ = parser.parse_known_args(argv)
    Path(os.environ["FAKE_FLOWR_RECORD"]).write_text(json.dumps(argv)) if os.environ.get("FAKE_FLOWR_RECORD") else None
    assert Path(args.ckpt_path).read_text().startswith("ema"), "the finetuned checkpoint must be the one loaded"
    marker = Path(os.environ.get("FAKE_FLOWR_STATE", "/nonexistent"))
    if os.environ.get("FAKE_FLOWR_OOM_ONCE") and not marker.exists():
        marker.write_text("1")
        print("torch.OutOfMemoryError: CUDA out of memory.", file=sys.stderr)
        return 1
    if os.environ.get("FAKE_FLOWR_ZERO_VALID"):
        print("Sampling iteration 1\nValidity rate: 0.0\nTypeError: exceptions must derive from BaseException", file=sys.stderr)
        return 1
    n = int(args.sample_n_molecules_per_target)
    text = "".join(BLOCK.format(i=i, aff=6.0 + i * 0.1, pki=5.5) for i in range(n))
    Path(args.save_dir, f"samples_{Path(args.pdb_file).stem}.sdf").write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
