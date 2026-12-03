"""Patch the upstream FLOWR.root source at IMAGE BUILD time.

The built-in tool patched /opt/flowr_root in place at the start of every job (run-flowr-finetune.sh and run-flowr.sh in
tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8, marker-guarded because workers are reused). In this image the same
edits are applied once, here, and a missing anchor fails the build instead of being skipped with a warning.

    python patch_flowr.py /opt/flowr_root

Upstream: jule-c/flowr_root @ 9ff49e892f38cdde1c6e68a98d1d2db8fddda8cb (MIT).

Edits, each ported from the wrapper unless noted:
  scriptutil.py        build_dm skips load_rdkit_mols when --use_smol is set; the checkpoint monitor key is
                       "val-pb-validity" (the model logs dashes, build_trainer's default had an underscore).
  finetune.py          util.load_dm -> util.build_dm (load_dm is LMDB-only); load_model unpacks 8 values; every
                       train.py-only argparse flag is filled with its default; a recorder writes
                       tamarind_best_checkpoint.json after fit (the best-checkpoint selector reads it).
                       NEW here: flowr_tracking.attach(trainer, args) before trainer.fit (live metrics).
  gen/generate_from_pdb.py
                       the rate prints divide by max(count, 1) (a generation with 0 valid ligands crashed).
  gen/utils.py         load_data_from_pdb forwards remove_aromaticity; check_substructure_match sanitizes a copy of the
                       whole reference (upstream fix b2263e2).
NOT carried: the runtime-cap wind-down patch (it reads a sentinel only the built-in platform worker writes) and the
`interaction_conditional` getattr guard (only the ligand-only mode, which this tool does not serve, hits it).
"""

import re
import sys
from pathlib import Path

MARK_V1 = "# tamarind-flowr-finetune-patch v1"
MARK_V2 = "# tamarind-flowr-finetune-best-ckpt v2"
FIT_ANCHOR = "    trainer.fit(\n"
DONE_ANCHOR = '    print("Training complete.")\n'


def fail(message: str):
    sys.exit(f"patch_flowr: {message}")


def patch_scriptutil(root: Path) -> None:
    path = root / "flowr" / "scriptutil.py"
    src = path.read_text()
    old = (
        "    # Load training molecules\n    if train_mols is None:\n        data_path = args.data_path if args.data_path is not None else args.data_paths\n"
        "        train_mols, val_mols, test_mols = load_rdkit_mols(\n            data_path,\n            train_ids=idx_train,\n"
        "            val_ids=idx_val,\n            test_ids=idx_test,\n        )\n"
    )
    new = (
        "    # Load training molecules\n    if train_mols is None and not getattr(args, 'use_smol', False):\n"
        "        data_path = args.data_path if args.data_path is not None else args.data_paths\n"
        "        train_mols, val_mols, test_mols = load_rdkit_mols(\n            data_path,\n            train_ids=idx_train,\n"
        "            val_ids=idx_val,\n            test_ids=idx_test,\n        )\n    elif train_mols is None:\n"
        "        train_mols = val_mols = test_mols = None\n"
    )
    if src.count(old) != 1:
        fail(f"scriptutil.py: the build_dm load_rdkit_mols block was found {src.count(old)} times, expected 1")
    src = src.replace(old, new, 1)
    if 'monitor_metric="val-pb_validity"' not in src:
        fail('scriptutil.py: monitor_metric="val-pb_validity" not found')
    src = src.replace('monitor_metric="val-pb_validity"', 'monitor_metric="val-pb-validity"')
    path.write_text(src)


PARSE_DEFAULTS = '''
    import argparse as _argparse, re as _re, inspect as _inspect, importlib as _importlib
    _train = _importlib.import_module('flowr.train')
    _train_parser = _argparse.ArgumentParser()
    _train_src = _inspect.getsource(_train)
    for _ln in _re.findall(r"parser\\.add_argument\\([^)]*\\)", _train_src, _re.S):
        try:
            exec("_train_parser." + _ln.split("parser.", 1)[1])
        except Exception:
            pass
    _defaults = vars(_train_parser.parse_known_args([])[0])
    for _k, _v in _defaults.items():
        if not hasattr(args, _k):
            setattr(args, _k, _v)
'''

RECORDER = '''    from lightning.pytorch import Callback as _TamarindCallback

    class _TamarindFinalValidation(_TamarindCallback):
        # The latest validation's (epoch, step, score), taken the way ModelCheckpoint's
        # _monitor_candidates names and scores it, on EVERY validation.
        final = None

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            _m = trainer.callback_metrics

            def _pos(key, default):
                _v = _m.get(key)
                return int(_v.item()) if hasattr(_v, "item") else int(default)

            _v = _m.get(getattr(trainer.checkpoint_callback, "monitor", None))
            self.final = {"epoch": _pos("epoch", trainer.current_epoch),
                          "step": _pos("step", trainer.global_step),
                          "score": float(_v) if _v is not None else None}

    _tamarind_final_val = _TamarindFinalValidation()
    trainer.callbacks.append(_tamarind_final_val)
    # Live metrics to Tamarind (this repo's flowr_tracking.py, on PYTHONPATH).
    import flowr_tracking as _tamarind_tracking
    _tamarind_tracking.attach(trainer, args)
'''

DUMP = '''    if trainer.is_global_zero:
        import json as _json, os as _os
        _cb = trainer.checkpoint_callback
        _score = getattr(_cb, "best_model_score", None)
        # Complexes each validation actually scored: the pocket val_dataloader runs the
        # whole val_dataset (no subset, no drop_last) and generates one ligand per item,
        # all counted in PoseBustersValidity.n_mols. None if unreadable -> ship last.
        try:
            _scored = int(len(trainer.datamodule.val_dataset))
        except Exception:
            _scored = None
        with open(_os.path.join(args.save_dir, "tamarind_best_checkpoint.json"), "w") as _f:
            _json.dump({
                "best_model_path": getattr(_cb, "best_model_path", "") or "",
                "best_model_score": float(_score) if _score is not None else None,
                "monitor": getattr(_cb, "monitor", None),
                "mode": getattr(_cb, "mode", None),
                "last_model_path": getattr(_cb, "last_model_path", "") or "",
                # Every kept checkpoint's score, so the selector can see ties.
                "best_k_models": {str(_k): float(_v) for _k, _v in (getattr(_cb, "best_k_models", None) or {}).items()},
                "val_scored": _scored,
                "final_validation": _tamarind_final_val.final,
                # Step of the callback's most recent save, i.e. last.ckpt's (every save
                # path writes last at its own step). Private attr: None -> ship last.
                "last_saved_step": getattr(_cb, "_last_global_step_saved", None),
            }, _f)
'''


def patch_finetune(root: Path) -> None:
    path = root / "flowr" / "finetune.py"
    src = path.read_text()
    if MARK_V1 in src or MARK_V2 in src:
        fail("finetune.py is already patched")

    # 1) util.load_dm(...) -> util.build_dm(...), dropping the arguments build_dm does not accept.
    def _load_dm(match: "re.Match[str]") -> str:
        block = match.group(0).replace("util.load_dm", "util.build_dm", 1)
        block = re.sub(r"^\s*hparams,\s*\n", "", block, count=1, flags=re.MULTILINE)
        return re.sub(r"^\s*train_mode=True,\s*\n", "", block, count=1, flags=re.MULTILINE)

    src, n = re.subn(r"dm\s*=\s*util\.load_dm\(.*?\)", _load_dm, src, count=1, flags=re.DOTALL)
    if n != 1:
        fail("finetune.py: `dm = util.load_dm(...)` not found")

    # 2) load_model returns 8 values; the pinned finetune.py unpacks 7.
    def _load_model(match: "re.Match[str]") -> str:
        block = match.group(0)
        if "vocab_pocket_res" not in block and "vocab_pocket_atoms," in block:
            block = block.replace("vocab_pocket_atoms,", "vocab_pocket_atoms,\n        vocab_pocket_res,", 1)
        return block

    src, n = re.subn(r"\(\s*model,.*?\)\s*=\s*util\.load_model\(.*?\)", _load_model, src, count=1, flags=re.DOTALL)
    if n != 1 or "vocab_pocket_res" not in src:
        fail("finetune.py: the load_model unpacking was not found or not patched")

    # 3) every train.py-only argument gets its argparse default.
    src, n = re.subn(r"(args\s*=\s*parser\.parse_args\(\)\s*\n)", lambda m: m.group(1) + PARSE_DEFAULTS, src, count=1)
    if n != 1:
        fail("finetune.py: `args = parser.parse_args()` not found")

    # 4) recorder + tracking before fit, verdict dump after the training-complete print.
    if src.count(FIT_ANCHOR) != 1 or src.count(DONE_ANCHOR) != 1:
        fail(f"finetune.py: anchors found {src.count(FIT_ANCHOR)}x/{src.count(DONE_ANCHOR)}x, expected 1/1")
    src = src.replace(FIT_ANCHOR, RECORDER + FIT_ANCHOR, 1)
    src = src.replace(DONE_ANCHOR, DONE_ANCHOR + DUMP, 1)
    path.write_text(f"{MARK_V1}\n{MARK_V2}\n{src}")


def patch_gen(root: Path) -> None:
    # Only the pocket generator: generate_from_sdf_mol.py (ligand-only mode) is not served by this tool.
    path = root / "flowr" / "gen" / "generate_from_pdb.py"
    src = path.read_text()
    a, b = "len(all_gen_ligs) / n_ligands", "len(gen_ligs) / num_sampled"
    if a not in src and b not in src:
        fail("gen/generate_from_pdb.py: neither unguarded rate divisor found")
    src = src.replace(a, "len(all_gen_ligs) / max(n_ligands, 1)").replace(b, "len(gen_ligs) / max(num_sampled, 1)")
    path.write_text(src)

    path = root / "flowr" / "gen" / "utils.py"
    src = path.read_text()
    old = "system = system.remove_hs(include_ligand=remove_hs)"
    if old not in src:
        fail("gen/utils.py: `system = system.remove_hs(include_ligand=remove_hs)` not found")
    src = src.replace(old, "system = system.remove_hs(include_ligand=remove_hs, remove_aromaticity=remove_aromaticity)")
    old = "\n    expected_submol = Chem.RWMol(ref_mol)\n"
    if src.count(old) != 1:
        fail(f"gen/utils.py: check_substructure_match anchor found {src.count(old)} times, expected 1")
    src = src.replace(
        old,
        "\n    _ref_sanitized = Chem.Mol(ref_mol)\n    try:\n        Chem.SanitizeMol(_ref_sanitized)\n"
        "    except Exception:\n        _ref_sanitized = ref_mol\n    expected_submol = Chem.RWMol(_ref_sanitized)\n")
    path.write_text(src)


def main(argv: list[str]) -> int:
    root = Path(argv[0] if argv else "/opt/flowr_root")
    patch_scriptutil(root)
    patch_finetune(root)
    patch_gen(root)
    print(f"patch_flowr: patched {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
