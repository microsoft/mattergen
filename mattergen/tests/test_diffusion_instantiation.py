# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../../scripts"))

import hydra
import pytest
import wandb

from mattergen.common.utils.globals import MODELS_PROJECT_ROOT
from mattergen.scripts.run import mattergen_main

CONFIG_DIR = os.path.join(MODELS_PROJECT_ROOT, "conf")


def test_wandb_logger_settings_instantiation() -> None:
    with hydra.initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.1"):
        config = hydra.compose(config_name="default")

    settings = hydra.utils.instantiate(config.trainer.logger.settings)
    assert isinstance(settings, wandb.Settings)
    assert settings.x_save_requirements is False


def test_configure_optimizers_drops_legacy_scheduler_verbose() -> None:
    from functools import partial

    import torch

    from mattergen.diffusion.lightning_module import DiffusionLightningModule

    class _DummyDiffusion(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    module = DiffusionLightningModule(
        diffusion_module=_DummyDiffusion(),  # type: ignore[arg-type]
        scheduler_partials=[
            {
                "scheduler": partial(
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                    factor=0.5,
                    verbose=True,
                ),
                "monitor": "loss_train",
            }
        ],
    )
    optimizers, schedulers = module.configure_optimizers()
    assert len(optimizers) == 1
    assert isinstance(schedulers[0]["scheduler"], torch.optim.lr_scheduler.ReduceLROnPlateau)

    # Schedulers accepting `verbose` or `**kwargs` must keep `verbose` intact.
    seen: list[bool] = []

    def _explicit_verbose(optimizer: torch.optim.Optimizer, verbose: bool = False) -> object:
        seen.append(verbose)
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    def _var_kw(optimizer: torch.optim.Optimizer, **kwargs: object) -> object:
        seen.append(bool(kwargs.get("verbose")))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    for fn in (_explicit_verbose, _var_kw):
        m = DiffusionLightningModule(
            diffusion_module=_DummyDiffusion(),  # type: ignore[arg-type]
            scheduler_partials=[{"scheduler": partial(fn, verbose=True), "monitor": "loss_train"}],
        )
        m.configure_optimizers()
    assert seen == [True, True]


def test_trainer_fit_resume_with_weights_only_true(tmp_path: "os.PathLike[str]") -> None:
    from pathlib import Path

    import pytorch_lightning as pl
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader

    from mattergen.common.data.chemgraph import ChemGraph, ChemGraphBatch
    from mattergen.diffusion.lightning_module import DiffusionLightningModule
    from mattergen.diffusion.run import AddConfigCallback

    with hydra.initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.1"):
        cfg = hydra.compose(
            config_name="default",
            overrides=[
                "lightning_module.diffusion_module.model.gemnet.num_blocks=1",
                "lightning_module.diffusion_module.model.hidden_dim=16",
                "trainer.accelerator=cpu",
                "trainer.devices=1",
                "trainer.max_epochs=1",
                "~trainer.logger",
                "~trainer.strategy",
            ],
        )

    lm = hydra.utils.instantiate(cfg.lightning_module)
    g = ChemGraph(
        atomic_numbers=torch.tensor([3, 8], dtype=torch.long),
        pos=torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=torch.float32),
        cell=torch.eye(3, dtype=torch.float32).unsqueeze(0) * 4.0,
        num_atoms=torch.tensor([2], dtype=torch.long),
        num_nodes=2,
    )
    batch = ChemGraphBatch.from_data_list([g, g])
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    ckpt_dir = Path(tmp_path) / "checkpoints"

    def _make_callbacks() -> list[pl.Callback]:
        callbacks = [hydra.utils.instantiate(c) for c in cfg.trainer.callbacks]
        callbacks.append(AddConfigCallback(cfg_dict))
        callbacks.append(pl.callbacks.ModelCheckpoint(dirpath=str(ckpt_dir)))
        return callbacks

    t1 = pl.Trainer(
        default_root_dir=str(tmp_path),
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=pl.loggers.CSVLogger(str(tmp_path), version=0),
        limit_train_batches=1,
        limit_val_batches=1,
        callbacks=_make_callbacks(),
    )
    t1.fit(
        lm,
        train_dataloaders=DataLoader([batch], batch_size=None),
        val_dataloaders=DataLoader([batch], batch_size=None),
    )
    ckpts = list(ckpt_dir.glob("*.ckpt"))
    assert len(ckpts) == 1
    ckpt_path = str(ckpts[0])

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert len(raw_ckpt["optimizer_states"]) == 1
    assert len(raw_ckpt["lr_schedulers"]) == 1

    reloaded_from_ckpt = DiffusionLightningModule.load_from_checkpoint(ckpt_path, map_location="cpu")
    assert isinstance(reloaded_from_ckpt, DiffusionLightningModule)

    reloaded, incompat = DiffusionLightningModule.load_from_checkpoint_and_config(
        ckpt_path, cfg.lightning_module, map_location="cpu"
    )
    assert len(incompat.missing_keys) == 0 and len(incompat.unexpected_keys) == 0

    t2 = pl.Trainer(
        default_root_dir=str(tmp_path),
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=pl.loggers.CSVLogger(str(tmp_path), version=0),
        limit_train_batches=1,
        limit_val_batches=1,
        callbacks=_make_callbacks(),
    )
    t2.fit(
        reloaded,
        train_dataloaders=DataLoader([batch], batch_size=None),
        val_dataloaders=DataLoader([batch], batch_size=None),
        ckpt_path=ckpt_path,
        weights_only=True,
    )
    assert t2.current_epoch == 2
    assert t2.global_step == 2


@pytest.mark.parametrize("config_name", ["default"])
def test_train_on_one_batch(config_name: str) -> None:
    # Tests that the model can be instantiated and trained on one batch.

    # override some config options to make the run short.
    overrides = [
        "trainer.max_epochs=1",
        "+trainer.overfit_batches=1",
        "trainer.check_val_every_n_epoch=1",
        "lightning_module.diffusion_module.model.gemnet.num_blocks=1",
        "lightning_module.diffusion_module.model.gemnet.max_neighbors=5",
        "lightning_module.diffusion_module.model.hidden_dim=16",
        "data_module.batch_size.train=8",
        "data_module.batch_size.val=8",
        "data_module.batch_size.test=8",
        "+trainer.limit_val_batches=1",
        "+trainer.limit_test_batches=1",
        "trainer.accelerator=cpu",
        "~trainer.logger",  # wandb does not work in CI
    ]
    with hydra.initialize_config_dir(config_dir=CONFIG_DIR):
        config = hydra.compose(config_name=config_name, overrides=overrides)

    _ = mattergen_main(config)
    # if we reach this, the test passed.
    assert True
