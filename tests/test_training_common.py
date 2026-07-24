from types import SimpleNamespace

from omegaconf import OmegaConf

from slim.training import stage1, stage2
from slim.training.common import steps_from_epochs


def test_training_entries_build_accelerator_from_config(monkeypatch):
    captured = []

    def fake_accelerator(**kwargs):
        captured.append(kwargs)
        return kwargs

    monkeypatch.setattr(stage1, "Accelerator", fake_accelerator)
    monkeypatch.setattr(stage2, "Accelerator", fake_accelerator)
    cfg = OmegaConf.create({"training": {"gradient_accumulation_steps": 3}})

    stage1._build_accelerator(cfg)
    stage2._build_accelerator(cfg)

    assert [
        item["gradient_accumulation_plugin"].num_steps for item in captured
    ] == [3, 3]


def test_steps_from_epochs_uses_actual_accelerator_accumulation():
    cfg = OmegaConf.create(
        {
            "data": {"per_device_batch_size": 8},
            "training": {
                "gradient_accumulation_steps": 99,
                "max_epochs": 3,
                "max_train_steps": 1000,
            },
        }
    )
    accelerator = SimpleNamespace(num_processes=4, gradient_accumulation_steps=2)
    dataset = list(range(1000))

    steps_per_epoch, max_train_steps = steps_from_epochs(
        cfg, dataset, accelerator
    )

    assert steps_per_epoch == 16
    assert max_train_steps == 48
