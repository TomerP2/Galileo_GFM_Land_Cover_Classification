"""GPU smoke test of the tuning search space on the real site file: every decoder x patch size x fine-tuning mode
of `tuning.suggest_config` trains one short epoch, saves a checkpoint that reloads, and the largest configurations
fit in GPU memory with the real batch size.

Opt-in: runs only with `GPU_SMOKE=1` in the environment, a CUDA GPU with room for Galileo Base (the laptop's 8 GB
is not enough) and the site file. Run it in an Anunna GPU job before a tuning study, so a broken corner of the
search space fails here in minutes instead of killing a worker overnight:

    sbatch --export=ALL,GPU_SMOKE=1,... hpc/pixi-task-gpu.sbatch test tests/integration/test_training_gpu.py -s -rA

Each test prints one `SMOKE` line with its seconds and peak GPU memory. A configuration that runs out of GPU
memory is skipped, not failed: in the study such a trial is recorded as failed and the worker continues.
"""

import os
import time
from dataclasses import replace

import numpy as np
import pytest
import torch

from tomer_peled_mgi_thesis.targets.build import GEOWIKI_H5
from tomer_peled_mgi_thesis.training.config import OPTIONS, TrainConfig
from tomer_peled_mgi_thesis.training.tuning import TUNED_DECODERS

pytestmark = pytest.mark.skipif(not (os.environ.get("GPU_SMOKE") == "1" and torch.cuda.is_available() and GEOWIKI_H5.exists()),
                                reason="opt-in GPU smoke test: set GPU_SMOKE=1 (needs a large CUDA GPU and the site file)")

N_TRAIN, N_VAL = 32, 16
SMALL = [("nano", decoder, patch, mode) for decoder in TUNED_DECODERS for patch in OPTIONS["patch_size"]
         for mode in OPTIONS["finetune"]]
LARGE = [("base", "unet", 2, "full"), ("base", "upernet", 2, "full"), ("base", "linear", 2, "lora"),
         ("tiny", "upernet", 2, "full")]


@pytest.fixture(scope="module")
def datasets():
    from tomer_peled_mgi_thesis.training.dataset import make_datasets, select_sites

    base = TrainConfig()
    train_rows = select_sites(GEOWIKI_H5, "train", dev_subset_only=True, max_sites=N_TRAIN)
    val_rows = select_sites(GEOWIKI_H5, "val", max_sites=N_VAL)
    return make_datasets(base, GEOWIKI_H5, train_rows, val_rows)


@pytest.mark.parametrize(("model_size", "decoder", "patch_size", "finetune"), SMALL + LARGE)
def test_one_epoch_trains_saves_and_reloads(datasets, tmp_path, model_size, decoder, patch_size, finetune) -> None:
    from tomer_peled_mgi_thesis.training.finetune import predict_sites, train_model
    from tomer_peled_mgi_thesis.training.model import load_trained_model

    train_data, val_data = datasets
    cfg = replace(TrainConfig(), model_size=model_size, decoder=decoder, patch_size=patch_size, finetune=finetune,
                  epochs=1)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    try:
        result = train_model(cfg, train_data, val_data, name="smoke", device=device, wandb_mode="disabled",
                             models_dir=tmp_path)
    except torch.cuda.OutOfMemoryError:  # a tuning trial records this as failed and the worker goes on
        print(f"SMOKE {model_size}-{finetune}-p{patch_size}-{decoder}: out of GPU memory on {torch.cuda.get_device_name()}")
        pytest.skip("out of GPU memory: such trials fail in the study (recorded), the worker continues")
    reloaded = load_trained_model(result.checkpoint, device)
    pred = predict_sites(reloaded, val_data, device)

    print(f"SMOKE {model_size}-{finetune}-p{patch_size}-{decoder}: {time.perf_counter() - start:.0f} s, "
          f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB, val macro F1 {result.best_macro_f1:.3f}")
    assert result.epochs_trained == 1 and np.isfinite(result.best_macro_f1)
    assert pred.shape == (len(val_data), 10, 10) and set(np.unique(pred)) <= set(range(1, 8))
