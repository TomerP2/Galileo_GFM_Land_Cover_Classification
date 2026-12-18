"""Galileo land cover training (notebook 3.03): loader, model, training loop, metrics and tuning.

The layout follows `src/` of the Galileo repository (https://github.com/nasaharvest/galileo, MIT licence,
commit `GALILEO_COMMIT` in `inputs.galileo_ee`):

    config.py       TrainConfig: one training run (Galileo: src/config.py, src/data/config.py)
    dataset.py      HDF5 site file -> Galileo inputs, augmentation (Galileo: src/data/dataset.py, src/eval/eval.py)
    encoder.py      Galileo encoder returning several depths (Galileo: single_file_galileo.Encoder)
    decoders.py     heads: linear (Galileo EncoderWithHead), MLP, random forest, U-Net, UPerNet (TerraTorch)
    model.py        GalileoSegmenter: encoder + head + fine-tuning mode, checkpoint reloading
    finetune.py     training loop, evaluation, checkpoints, W&B (Galileo: src/eval/finetune.py)
    metrics.py      scores on labelled cells (Galileo: src/eval/metrics.py)
    tuning.py       Optuna single-objective TPE over the proposal's six hyperparameters, time limit per trial
    experiments.py  configurations of research questions 1, 2a and 2b
    __main__.py     `train-galileo` / `tune-galileo` commands (Slurm jobs on Anunna)

Code copied from Galileo is marked as in `inputs.galileo_ee`: `# Galileo: <file> (verbatim)` or
`(changed: <reason>)`; `# new` marks code written for this project where it sits next to Galileo code.
Code without a marker is this project's own.
"""
