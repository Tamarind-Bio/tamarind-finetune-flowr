# FLOWR.root Finetuning + LoRA

Finetune [FLOWR.root](https://github.com/jule-c/flowr_root), a flow-matching generator of 3D ligands for a protein pocket
that also predicts binding affinity, on your own protein-ligand complexes on Tamarind (LoRA adapter or full finetune), watch
the live curves, and generate or score ligands with the finetuned checkpoint. Open source; fork it to change the training.

## What it trains

Upstream's `flowr.finetune` (pocket architecture with the affinity head, loss weights as in the built-in tool) from the
base `flowr_root.ckpt`, on a zip of paired complexes: `1abc.pdb` + `1abc.sdf` with a shared stem (at least 4 pairs; any
extension case). Affinity labels are read from SDF tags (`pic50`, `pki`, `pkd`, `pec50`) or an optional `metadata.csv` with
a `system_id` column (the stem) and any of those columns (it overrides the tags). The data steps are the built-in tool's:
unzip with a traversal check, hydrogens stripped from the proteins, a deterministic 90/10 split in sorted file order (the
**last** files validate, at least one), pocket-residue sidecars (8.0 A), preprocessing to `.smol` (7.0 A), statistics files.

| Input | Meaning |
|---|---|
| `trainingDataFile` | Zip of paired `.pdb` and `.sdf` files (required). |
| `metadataFile` | Optional CSV of affinity labels. |

## Settings

| Setting | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `finetuneMode` | choice | `lora` | `lora`, `base` | LoRA adapter, or a full finetune of the ligand decoder and pocket encoder. |
| `epochs` | int | 30 | 1 to 500 | Validation, and the checkpoint it saves, runs every 2 epochs: with an odd count the last epoch is not in the shipped model (as in the built-in tool), and with 1 epoch no validation runs, so the model has no `val/pb_validity`. |
| `lr` | float | 0.0001 | | Initial learning rate (exponential schedule, gamma 0.995). |
| `batchCost` | int | 4 | 1 to 32 | Per-batch cost budget. |
| `loraRank` | int | 16 | 1 to 128 | LoRA rank (lora mode). |
| `loraAlpha` | int | 32 | 1 to 256 | LoRA alpha (lora mode). |

Fixed, as in the built-in tool: seed 42, EMA 0.998, `val_check_epochs` 2, loss weights, `--predict_affinity` with weight 3.0.

## What it reports

Live, from a Lightning callback that the build patch attaches before `trainer.fit` (the hook point the built-in wrapper
already used for its checkpoint recorder): `train/<loss component>` and `train/loss` per step (every step for the first
500, then every 10th), `train/lr`, and every 2 epochs `val/<metric>` (generation metrics, PoseBusters checks, `val/pb_validity`)
and `epoch`. Native metric names, with dashes written as underscores.

**Objective: `val/pb_validity` (max).** It is the metric upstream's checkpoint callback monitors: the fraction of generated
ligands that pass PoseBusters, which measures physical plausibility, not the finetuning objective (the likelihood and
affinity the model trains on). There is no validation loss and no affinity metric among the validation metrics. The
validation set is the last 10% of the files by name, a single complex below 20 pairs, so the score is noisy and small
datasets are not comparable between runs; the split is deterministic, and the two sets are recorded with `tm.log_dataset`, without any complex that preprocessing skipped (upstream drops one it cannot process and trains on the rest).

Checkpoint: **one**, chosen at the end by the built-in tool's conservative selector (`flowr_select_checkpoint.py`): the last EMA
checkpoint, unless the best one beats it by at least 2 standard errors over at least 20 validation complexes. Because the
validation set has `pairs // 10` complexes, that needs **at least 200 pairs**; below that the last checkpoint always ships
(the selector says why on stderr). The platform's own "best checkpoint by objective" is not used, since it would pick the
highest of a few noisy validations. The registered model is labelled with the metrics logged at the step its weights were saved at (for `last` that is the last save, which is not always the final validation).

## Serving the model

A plain `FlowrPredictor` class (config.json declares the block by hand because the files it writes cannot be declared by a
decorator). It serves models trained here only: base-checkpoint runs and ligand-only (`lb`) generation stay on the built-in
`flowr` tool.

Inputs: `flowrTask` (`generate` or `affinity`; named `flowrTask` because `task` is reserved by the platform), `inputType`
(`sb-ref`: protein + reference ligand SDF; `sb-denovo`: protein + `priorCenter` "x y z"), `pdbFile`, `referenceLigandFile`,
`priorCenter`, `priorCenterFile`, `numMolecules` (10, 1 to 1000), `numHeavyAtoms` (25, sb-denovo), `conditionalMode`
(`off`, `substructure_inpainting` with `substructureAtoms`, `scaffold_hopping`, `scaffold_elaboration`, `linker_inpainting`,
`fragment_inpainting`, `core_growing`, `interaction_conditional`, `fragment_growing`), `growSize`, `ringSystemIndexing`,
`integrationSteps` (100), `pocketCutoff` (7), `diversityNoise` (0.1), `sampleMolSizes`, `seed` (42; blank draws one),
`anisotropicPrior`, `refLigandComPrior`, `refLigandComNoiseStd`, `filterValidUnique`, `filterDiversity`,
`diversityThreshold`, `geometryOptimization`, `posebustersFilter`, `interactionRecovery`, `filterCondSubstructure`,
`addHydrogens`, `computeInteractions`.

Outputs: `predictions.csv` (`molecule, smiles, pic50, pki, pkd, pec50, pdb_filepath`; `pdb_filepath` is blank for an affinity result, which mints no complexes), the generated
3D molecules as `samples_<protein>.sdf` (affinity: `gen_lig_with_aff.sdf`), and one `<JobName>_sample_<i>_DOCKED.pdb` per
generated molecule (protein + ligand). The files are declared in `config.json` (`finetune.predictor.producedOutputs`).
A CUDA OOM is retried once at half the batch; "no valid molecule", an unreadable reference ligand and a pocket with too
few residues are reported as input problems, as in the built-in tool.

## Differences from the built-in Tamarind tool

* **Memory 48Gi** (the built-in tool used 40Gi, which custom tools cannot declare). L40S, 4 CPUs, 24 h timeout, 50 Gi disk
  (up to 20 top checkpoints, each as raw and EMA weights, are kept in the training directory).
* **The upstream source patches happen at image build**, not at every job (`build_tools/patch_flowr.py`; a missing anchor
  fails the build). `mlflow` is installed in the image (the built-in wrapper ran `pip install mlflow` at job time and ignored a
  failure), pinned with `numpy` and `pyarrow` held to the environment's versions. `posebusters` is pinned.
* One checkpoint is registered, the selector's pick (see above). The built-in tool copied the same file to `model.ckpt`.
* The runtime-cap wind-down patch of the generators and the ligand-only `interaction_conditional` guard are not carried; the
  chemspace visualisation (`flowr_chemspace.py`, UMAP + strain) is not carried.
* The predictor's `task` is `flowrTask`; the form's `strainEnergies`, `posebustersCalc` and `chemspaceMaxMols` (chemspace only)
  are not inputs; the interactive viewer inputs are text.
* The weights come from upstream's public Google Drive folder (below), not from a Tamarind bucket.
* **A pair that cannot give a pocket is skipped with a message** that names it, and the other pairs go on: an SDF that is empty
  (zero bytes, or no record RDKit can read) or unparsable, a ligand with no atoms or coordinates, a PDB that Biopython cannot
  read or that is not UTF-8. The built-in tool's hydrogen-stripping and pocket steps crashed on these (a bare `supplier[0]`,
  `GetConformer()`, `get_structure()`, `read_text()`), failing the job; preprocessing already skipped a complex it could not process.
* **A split that built nothing is given a complex.** The 90/10 split is fixed by file order before anything is read, so with
  5 to 19 pairs the single validation complex can be one that is skipped (in the pocket step or in flowr's own
  preprocessing); the built-in tool then stopped at `assert systems` with the other complexes unused. Here the last complex
  built from the training split validates instead (or, if every training complex was skipped, the first one built from the
  validation split trains), with a message, and both splits are preprocessed again. A split that built a complex is never
  touched, so a run the built-in tool finished keeps its split; a donor split with fewer than two built complexes is refused
  with a message.

## Upstream and licences

Upstream: [jule-c/flowr_root](https://github.com/jule-c/flowr_root) @ `9ff49e892f38cdde1c6e68a98d1d2db8fddda8cb`, **MIT**.
Its `flowr_vis/` directory (the viewer) is under a restrictive source-available licence and is deleted from the image.
Weights: `flowr_root.ckpt` from the Google Drive folder upstream's README links
(`1NWpzTY-BG_9C4zXZndWlKwdu7UJNCYj8`), file id `1tti0P8-4Xqpdb4Rf19V_HNDp47VVEGdS`, fetched at build with `gdown` and checked
by size (677,535,671 bytes, the size of the checkpoint the built-in image carries); Drive publishes no checksum, so the build
prints the sha256 to record. **No licence is stated for the weights** (the README's MIT licence covers the code).

## Develop locally (CPU, no Docker, no GPU)

```bash
uv run --python 3.12 --with pytest --with rdkit --with biopython --with numpy \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests -q
```

The tests run the real `train.py`, `predictor.py`, `flowr_prep.py` (with RDKit and Biopython) and the selector against a
stand-in for upstream's trainer, generators and preprocessing functions (`tests/fake_flowr`). `tm_track.py` and
`dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
