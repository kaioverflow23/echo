"""Exercise checkpoint names and completed-epoch resume with Lightning."""

from pathlib import Path
from copy import deepcopy
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader

from configs.model import ECHOModelConfig
from optimization.coder_checkpoint import LatestStateCheckpoint, pl
from optimization.training import ECHOTrainingModule


class ResumeProbe(ECHOTrainingModule):
    """Use the real optimizer/schedulers while avoiding expensive field kernels."""

    def __init__(self, predictor):
        super().__init__(predictor, error_bound=0.05, loss_kind="rate")
        self.observed_epochs = set()
        self.restored_step = None
        self.restored_optimizer_state = None
        self.restored_schedulers = None

    def on_train_start(self):
        self.restored_step = self.global_step
        self.restored_optimizer_state = deepcopy(
            self.optimizers(use_pl_optimizer=False).state_dict()
        )
        self.restored_schedulers = deepcopy([s.state_dict() for s in self.lr_schedulers()])

    def training_step(self, batch, batch_idx):
        self.observed_epochs.add(self.current_epoch)
        optimizer = self.optimizers()
        optimizer.zero_grad()
        loss = self.predictor.theta.square().sum() + self.predictor.theta.sum()
        self.manual_backward(loss)
        optimizer.step()
        warmup, _ = self.lr_schedulers()
        if warmup.last_epoch < self.warmup_steps:
            warmup.step()
        return loss.detach()

    def validation_step(self, batch, batch_idx):
        self.log(self.validation_metric, self.predictor.theta.square().sum(),
                 on_epoch=True, batch_size=len(batch))


def checkpoint_callbacks(directory):
    return [
        pl.callbacks.ModelCheckpoint(
            dirpath=directory, filename="best_proxy", monitor="val/rate_proxy",
            mode="min", save_top_k=1, save_last=False,
            auto_insert_metric_name=False, save_on_train_epoch_end=False,
        ),
        LatestStateCheckpoint(directory / "last.ckpt"),
    ]


def fit_probe(directory, epochs, predictor, *, resume=None, samples=16):
    model = ResumeProbe(predictor)
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=epochs,
        callbacks=checkpoint_callbacks(directory), logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, DataLoader(torch.zeros(samples, 1), batch_size=8),
                DataLoader(torch.zeros(8, 1), batch_size=8), ckpt_path=resume)
    return model, trainer


class CheckpointTest(unittest.TestCase):
    def test_stable_names_and_exact_total_epochs_after_resume(self):
        config = ECHOModelConfig(dimensions=3, field_shape=(2, 3, 4), ablation="baseline")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first"
            fit_probe(first, 2, config.build())
            checkpoint = torch.load(first / "last.ckpt", map_location="cpu")
            self.assertEqual(checkpoint["global_step"], 4)
            self.assertEqual(checkpoint["loops"]["fit_loop"]["epoch_progress"]
                             ["current"]["completed"], 2)
            second = root / "continued"
            model, trainer = fit_probe(second, 5, config.build(),
                                       resume=str(first / "last.ckpt"))
            self.assertEqual(model.restored_step, 4)
            self.assertEqual(model.observed_epochs, {2, 3, 4})
            self.assertEqual(trainer.global_step, 10)
            previous = checkpoint["optimizer_states"][0]
            actual = model.restored_optimizer_state
            self.assertEqual(actual["param_groups"], previous["param_groups"])
            for key, value in previous["state"][0].items():
                self.assertTrue(torch.equal(actual["state"][0][key], value))
            self.assertEqual(model.restored_schedulers, checkpoint["lr_schedulers"])
            for directory in (first, second):
                self.assertEqual(sorted(p.name for p in directory.iterdir()),
                                 ["best_proxy.ckpt", "last.ckpt"])
            final = torch.load(second / "last.ckpt", map_location="cpu")
            self.assertEqual(final["loops"]["fit_loop"]["epoch_progress"]
                             ["current"]["completed"], 5)


if __name__ == "__main__":
    unittest.main()
