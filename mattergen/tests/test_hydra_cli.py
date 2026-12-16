# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import sys
from pathlib import Path

import hydra
import pytest
from omegaconf import DictConfig


@pytest.mark.parametrize("config_name", ["default", "finetune"])
def test_hydra_runs_in_output_directory(
    config_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "output"
    original_dir = Path.cwd()
    observed_dirs: list[Path] = []
    monkeypatch.setattr(sys, "argv", ["mattergen", f"hydra.run.dir={output_dir}"])

    @hydra.main(
        config_path=str(Path(__file__).parents[1] / "conf"),
        config_name=config_name,
    )
    def task(config: DictConfig) -> None:
        observed_dirs.append(Path.cwd())

    task()

    assert observed_dirs == [output_dir]
    assert Path.cwd() == original_dir
