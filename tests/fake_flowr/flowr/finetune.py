"""Fake `python -m flowr.finetune`: the same flags, the hook point the build patch adds (flowr_tracking.attach before fit),
upstream's checkpoint file names (epoch=E-step=S.ckpt and its -EMA twin, last.ckpt, last-EMA.ckpt) and the verdict file."""
import argparse
import json
import os
import sys
from pathlib import Path

import flowr_tracking


class Trainer:
    def __init__(self):
        self.callbacks = []
        self.callback_metrics = {}
        self.global_step = 0
        self.current_epoch = 0
        self.sanity_checking = False


def main(argv):
    parser = argparse.ArgumentParser()
    for flag in ("--data_path", "--save_dir", "--epochs", "--lr", "--batch_cost", "--lora_rank", "--lora_alpha",
                 "--ckpt_path", "--run_name"):
        parser.add_argument(flag)
    args, _ = parser.parse_known_args(argv)
    record = os.environ.get("FAKE_FLOWR_RECORD")
    if record:
        Path(record).write_text(json.dumps(argv))
    data = Path(args.data_path)
    for name in ("train.smol", "val.smol", "test.smol", "processed/train_stats.pt", "processed/val_stats.pt",
                 "processed/test_stats.pt"):
        assert (data / name).is_file(), f"build_dm needs {name}"
    assert Path(args.ckpt_path).is_file(), "the base checkpoint must exist"
    if os.environ.get("FAKE_FLOWR_FAIL_OOM"):
        print("torch.OutOfMemoryError: CUDA out of memory.", file=sys.stderr)
        return 1
    save = Path(args.save_dir)
    trainer = Trainer()
    flowr_tracking.attach(trainer, args)
    scored = int(os.environ.get("FAKE_FLOWR_VAL_SCORED", "5"))
    scores = [float(x) for x in os.environ.get("FAKE_FLOWR_SCORES", "0.40,0.90,0.50,0.55").split(",")]
    best_k, final, last_saved = {}, None, None
    # Lightning 2.6.0 saves nothing at a validation that does not enter the top-k, so last.ckpt then holds an earlier
    # validation's weights (and `last_saved_step` says which) while the final validation's score is a different one.
    skip_final_save = bool(os.environ.get("FAKE_FLOWR_FINAL_NOT_SAVED"))
    last_validated_epoch = (int(args.epochs) // 2) * 2
    step = 0
    for epoch in range(1, int(args.epochs) + 1):
        for _ in range(3):
            step += 1
            trainer.global_step, trainer.current_epoch = step, epoch
            trainer.callback_metrics = {"train-loss": 1.0 / step, "train-coord-loss": 0.5 / step, "lr-Adam": 1e-4}
            for cb in trainer.callbacks:
                cb.on_train_batch_end(trainer, None)
        if epoch % 2 == 0:
            score = scores[(epoch // 2 - 1) % len(scores)]
            trainer.callback_metrics = {"val-pb-validity": score, "val-sa": 0.7, "train-loss": 0.1}
            for cb in trainer.callbacks:
                cb.on_validation_end(trainer, None)
            final = {"epoch": epoch, "step": step, "score": score}
            if skip_final_save and epoch == last_validated_epoch:
                continue
            name = f"epoch={epoch}-step={step}"
            (save / f"{name}.ckpt").write_text(f"raw {name}")
            (save / f"{name}-EMA.ckpt").write_text(f"ema {name}")
            best_k[str(save / f"{name}.ckpt")] = score
            (save / "last.ckpt").write_text(f"raw {name}")
            (save / "last-EMA.ckpt").write_text(f"ema {name}")
            last_saved = step
    best_path = max(best_k, key=best_k.get) if best_k else ""
    (save / "tamarind_best_checkpoint.json").write_text(json.dumps({
        "best_model_path": best_path, "best_model_score": best_k.get(best_path), "monitor": "val-pb-validity",
        "mode": "max", "last_model_path": str(save / "last.ckpt"), "best_k_models": best_k, "val_scored": scored,
        "final_validation": final, "last_saved_step": last_saved}))
    print("Training complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
