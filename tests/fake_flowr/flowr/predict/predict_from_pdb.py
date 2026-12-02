"""Fake flowr.predict.predict_from_pdb (affinity): copies the ligand set to gen_lig_with_aff.sdf with tags added."""
import argparse
import json
import os
import sys
from pathlib import Path


def main(argv):
    parser = argparse.ArgumentParser()
    for flag in ("--pdb_file", "--ligand_file", "--ckpt_path", "--save_dir"):
        parser.add_argument(flag)
    args, _ = parser.parse_known_args(argv)
    if os.environ.get("FAKE_FLOWR_RECORD"):
        Path(os.environ["FAKE_FLOWR_RECORD"]).write_text(json.dumps(argv))
    assert Path(args.ckpt_path).read_text().startswith("ema")
    out = []
    for block in Path(args.ligand_file).read_text().split("$$$$\n"):
        if block.strip():
            out.append(block.rstrip("\n") + "\n>  <pic50>\n7.25\n\n$$$$\n")
    Path(args.save_dir, "gen_lig_with_aff.sdf").write_text("".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
