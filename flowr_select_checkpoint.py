# Vendored from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8, run_scripts/flowr_select_checkpoint.py (unchanged).
"""Pick the FLOWR.root finetune checkpoint to register. Conservative by design.

Stdlib only; run-flowr-finetune.sh calls it after ``python -m flowr.finetune`` and
copies the printed path to out/model.ckpt.

What upstream writes (jule-c/flowr_root @ 9ff49e8, lightning 2.6.0):

* ``scriptutil.build_trainer`` builds an ``EMAModelCheckpoint`` (``--use_ema``, which
  the wrapper always passes) into ``--save_dir`` with ``save_top_k=20`` (finetune.py),
  ``mode="max"``, ``save_last=True`` and no ``filename``: top-k files are
  ``epoch=E-step=S.ckpt`` (no metric in the name).
* ``EMAModelCheckpoint._save_checkpoint`` writes each file twice: raw weights at
  ``<name>.ckpt``, then EMA weights at ``<name>-EMA.ckpt``. Validation runs on the EMA
  weights (``evaluate_ema_weights_instead=True``), so a score belongs to the ``-EMA`` file.
* What ``last.ckpt`` / ``last-EMA.ckpt`` hold depends on the Lightning version. In 2.6.0
  ``on_validation_end`` rewrites last only when a top-k save happened at that step, so
  after more than 20 validations last can be an older top-k entry than the final
  validation. Through 2.5.x it rewrote last on EVERY validation, so last can hold a final
  validation that is NOT in ``best_k_models``. Neither ``best_k_models`` nor
  ``current_score`` (set only on a top-k save) says which. So the patch also records the
  final validation's ``(epoch, step, score)`` from a callback that runs on every
  validation, and the callback's last-save step; the selector resolves what last.ckpt
  actually holds from those, and refuses best when it cannot.

The old newest-by-mtime pick was always ``last-EMA.ckpt``. That stays the default:
a best-checkpoint change must never ship a model worse, in expectation, than it. The
monitored ``val-pb-validity`` is PoseBusters physical plausibility -- not the user's
finetune objective -- computed as ``valid / n`` over one generated ligand per validation
complex, and "best" is a max over up to 20 noisy validations (biased upward). So an
earlier checkpoint ships only when ALL hold, else last ships with a stderr warning:

* the patched finetune.py recorded a verdict (``BEST_JSON``) with ``best_model_path``,
  ``best_k_models``, ``val_scored`` (complexes each validation scored),
  ``final_validation`` and ``last_saved_step``, and those identify what last.ckpt holds;
* ``val_scored >= MIN_VAL_COMPLEXES`` (below it the normal approximation to the
  binomial behind the margin test is unreliable);
* the best score is finite and a proportion in [0, 1];
* no other kept checkpoint ties it (PB-validity saturates, and Lightning's ``max()``
  keeps the EARLIEST tie -- the least-trained model);
* it beats the last checkpoint's score by at least ``MARGIN_SE`` standard errors of the
  difference of two binomial proportions, pooled at the observed rate over
  ``val_scored`` (a one-sided two-proportion z-test at z = 2, ~2.3% false-positive rate
  for a single comparison). At n = 20 and rates near 0.8 that is a lead of ~0.25, i.e.
  five molecules; a one-molecule lead (0.05) is ~0.4 SE and does not ship.
* its ``-EMA`` twin exists. The raw ``<name>.ckpt`` is never a substitute: validation
  never scored those weights.
"""
import json
import math
import os
import re
import sys

#: Written by the finetune.py patch in run-flowr-finetune.sh. Keep the two in sync.
BEST_JSON = "tamarind_best_checkpoint.json"
CKPT_EXT = ".ckpt"
LAST_EMA = "last-EMA" + CKPT_EXT
LAST = "last" + CKPT_EXT

#: Floor on scored validation complexes; see the module docstring.
MIN_VAL_COMPLEXES = 20
#: Required lead of best over last, in standard errors of the difference.
MARGIN_SE = 2.0

_EPOCH_STEP = re.compile(r"epoch=(\d+)-step=(\d+)")


def ema_twin(path):
    """The ``-EMA`` file upstream writes beside ``path`` (EMAModelCheckpoint._ema_format_filepath)."""
    if path.endswith("-EMA" + CKPT_EXT):
        return path
    return path.replace(CKPT_EXT, "-EMA" + CKPT_EXT)


def _read_verdict(save_dir):
    path = os.path.join(save_dir, BEST_JSON)
    if not os.path.isfile(path):
        return None, f"{BEST_JSON} not found under {save_dir}"
    try:
        with open(path) as f:
            verdict = json.load(f)
    except (OSError, ValueError) as e:
        return None, f"{BEST_JSON} unreadable ({type(e).__name__}: {e})"
    if not isinstance(verdict, dict):
        return None, f"{BEST_JSON} is not an object"
    return verdict, None


def _last_checkpoint(save_dir):
    for name in (LAST_EMA, LAST):
        candidate = os.path.join(save_dir, name)
        if os.path.isfile(candidate):
            return candidate
    newest = None
    for root, _dirs, files in os.walk(save_dir):
        for name in files:
            if name.endswith(CKPT_EXT):
                candidate = os.path.join(root, name)
                mtime = os.path.getmtime(candidate)
                if newest is None or mtime > newest[0]:
                    newest = (mtime, candidate)
    return newest[1] if newest else None


def _order(path):
    """(epoch, step) from Lightning's default ``epoch=E-step=S`` name, or None."""
    m = _EPOCH_STEP.search(os.path.basename(path))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _as_score(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def margin_needed(best, last, n):
    """``MARGIN_SE`` standard errors of (best - last) for two binomial proportions over
    ``n`` trials each, pooled at the observed rate."""
    pooled = (best + last) / 2.0
    return MARGIN_SE * math.sqrt(2.0 * pooled * (1.0 - pooled) / n)


def _why_not_best(verdict):
    """None when the verdict supports shipping ``best_model_path`` over last, else why not."""
    best = verdict.get("best_model_path") or ""
    if not isinstance(best, str) or not best:
        return (f"checkpoint callback recorded no best_model_path "
                f"(monitor={verdict.get('monitor')!r}; validation may never have run)")
    n = verdict.get("val_scored")
    if isinstance(n, bool) or not isinstance(n, int):
        return "number of scored validation complexes was not recorded"
    if n < MIN_VAL_COMPLEXES:
        return (f"validation scored {n} complexes, fewer than {MIN_VAL_COMPLEXES}; "
                f"{verdict.get('monitor')} cannot tell checkpoints apart at that size")
    top_k = verdict.get("best_k_models")
    if not isinstance(top_k, dict) or not top_k:
        return "checkpoint callback recorded no best_k_models, so ties cannot be ruled out"
    scores = {path: _as_score(score) for path, score in top_k.items()}
    best_score = scores.get(best)
    if best_score is None:
        return f"best_model_path {best!r} is not among best_k_models"
    if not math.isfinite(best_score):
        return f"best score {best_score} is not finite"
    if not 0.0 <= best_score <= 1.0:
        return f"best score {best_score} is not a proportion; the margin test does not apply"
    if any(_order(path) is None for path in scores):
        return "a top-k checkpoint name has no epoch=E-step=S, so checkpoints cannot be ordered"
    tied = sorted((p for p, v in scores.items() if p != best and v == best_score), key=_order)
    if tied:
        return (f"best score {best_score} is tied by {len(tied)} other checkpoint(s), latest "
                f"{os.path.basename(tied[-1])}; the metric does not separate them")
    held, problem = _held_by_last(verdict, scores)
    if problem:
        return problem
    last_pos, last_score, last_what = held
    if _order(best) == last_pos:
        return None  # the best IS what last.ckpt holds
    if not (math.isfinite(last_score) and 0.0 <= last_score <= 1.0):
        return f"last checkpoint's score {last_score} is not a finite proportion"
    need = margin_needed(best_score, last_score, n)
    if best_score - last_score < need:
        return (f"best {os.path.basename(best)} ({best_score:.3f}) leads the last checkpoint "
                f"({last_what}, {last_score:.3f}) by {best_score - last_score:.3f}, "
                f"under the {need:.3f} ({MARGIN_SE:g} SE at n={n}) needed to call it better")
    return None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _held_by_last(verdict, scores):
    """``((epoch, step), score, description)`` of what last.ckpt holds, or ``(None, why)``.

    Every save writes last at the save's step, so ``last_saved_step`` is last.ckpt's step.
    It is either the final validation (always through Lightning 2.5.x; in 2.6.0 when that
    validation entered the top-k) or, in 2.6.0, the newest top-k entry."""
    final = verdict.get("final_validation")
    if not isinstance(final, dict) or not (_is_int(final.get("epoch")) and _is_int(final.get("step"))):
        return None, "the final validation's epoch/step/score was not recorded"
    saved_step = verdict.get("last_saved_step")
    if not _is_int(saved_step):
        return None, "the step of the last checkpoint's save was not recorded"
    if final["step"] == saved_step:
        pos = (final["epoch"], final["step"])
        return (pos, _as_score(final.get("score")), f"final validation epoch={pos[0]}-step={pos[1]}"), None
    at_step = [path for path in scores if _order(path)[1] == saved_step]
    if len(at_step) != 1:
        return None, (f"last.ckpt was saved at step {saved_step}, which matches neither the final "
                      f"validation (step {final['step']}) nor exactly one top-k checkpoint")
    return (_order(at_step[0]), scores[at_step[0]], os.path.basename(at_step[0])), None


def select_checkpoint(save_dir):
    """Return ``(path, how)``; ``how`` is ``"best"`` or ``"last-fallback"``. ``path`` is
    None when the run left no checkpoint at all."""
    verdict, problem = _read_verdict(save_dir)
    if verdict is not None:
        problem = _why_not_best(verdict)
    if not problem:
        best = verdict["best_model_path"]
        if not os.path.isabs(best):
            best = os.path.join(save_dir, best)
        # An EMA run (the wrapper always passes --use_ema) scored the -EMA weights; a
        # missing twin must not be replaced by the raw file validation never scored.
        ema_run = os.path.isfile(os.path.join(save_dir, LAST_EMA))
        candidate = ema_twin(best) if ema_run else best
        if os.path.isfile(candidate):
            return candidate, "best"
        problem = f"scored checkpoint {candidate!r} does not exist"
    print(f"WARNING [flowr-finetune] not claiming a best checkpoint: {problem}. "
          f"Shipping the LAST checkpoint.", file=sys.stderr)
    return _last_checkpoint(save_dir), "last-fallback"


def main(argv):
    if len(argv) != 2:
        print(f"usage: {argv[0]} SAVE_DIR", file=sys.stderr)
        return 2
    save_dir = argv[1]
    path, how = select_checkpoint(save_dir)
    if not path:
        print(f"ERROR: no .ckpt under {save_dir}", file=sys.stderr)
        return 1
    verdict, _ = _read_verdict(save_dir)
    if how == "best" and verdict:
        print(f"[flowr-finetune] selected best checkpoint {path} "
              f"({verdict.get('monitor')}={verdict.get('best_model_score')}, "
              f"n={verdict.get('val_scored')})", file=sys.stderr)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
