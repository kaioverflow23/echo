"""Check timestamp isolation and manifest replay without reading field payloads."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from configs.data import ClimateDataConfig, climate_data_config
from dataset.data_module import ClimateCausalDataModule
from evaluation.compress import _evaluation_dataset
from optimization.train import _apply_dataset_split_defaults, build_parser


class TimestampSplitTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        metadata = {"variables": {
            var: {"shape": [9, 128, 256], "output_dtype": "fp32"}
            for var in ("u", "t")
        }}
        (self.root / "metadata.json").write_text(json.dumps(metadata))
        for var in ("u", "t"):
            for year in ("2020", "2021"):
                month = self.root / var / year / "01"
                month.mkdir(parents=True)
                for hour in range(10):
                    (month / f"{year}0101{hour:02d}.fp32").touch()
        self.config = ClimateDataConfig(
            data_root=str(self.root), dataset_name="era5-low", split_ratios=(6, 2, 2),
        )

    def test_disjoint_complete_reproducible_splits(self):
        module = ClimateCausalDataModule(self.config)
        module.setup("fit")
        splits = [module.train_dataset, module.val_dataset, module.test_dataset]
        self.assertEqual([len(split) for split in splits], [12, 4, 4])
        indices = [set(split.indices) for split in splits]
        self.assertEqual(set.union(*indices), set(range(20)))
        for left, right in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(indices[left] & indices[right])
        self.assertNotEqual(splits[0].indices, list(range(12)))
        module.setup("test")
        module.setup("predict")
        self.assertIs(module.train_dataset, splits[0])
        self.assertIs(module.predict_dataset, splits[2])

        replay_config = climate_data_config(json.loads(json.dumps(asdict(self.config))))
        replay = ClimateCausalDataModule(replay_config)
        replay.setup("test")
        self.assertEqual(replay.test_dataset.indices, splits[2].indices)
        other = ClimateCausalDataModule(replace(self.config, var_name="t"))
        other.setup("validate")
        self.assertEqual(other.val_dataset.indices, splits[1].indices)
        different = ClimateCausalDataModule(replace(self.config, split_seed=43))
        different.setup("fit")
        self.assertNotEqual(different.train_dataset.indices, splits[0].indices)

    def test_evaluation_replays_manifest_for_each_split(self):
        module = ClimateCausalDataModule(self.config)
        module.setup()
        manifest = {"data_config": json.loads(json.dumps(asdict(self.config)))}
        for name in ("train", "val", "test"):
            with self.subTest(split=name):
                selected, full = _evaluation_dataset(
                    manifest, "era5-low", "u", self.root, name,
                )
                self.assertEqual(selected.indices, getattr(module, f"{name}_dataset").indices)
                self.assertEqual(len(full), 20)
        selected, full = _evaluation_dataset(manifest, "era5-low", "u", self.root, "all")
        self.assertIs(selected, full)
        self.assertEqual(len(full), 20)

    def test_legacy_year_splits(self):
        for ratio, expected in ((None, [10, 10, 10]), (0.8, [8, 2, 10])):
            config = replace(
                self.config, split_ratios=None, train_years=("2020",),
                val_years=("2021",) if ratio is None else None,
                train_ratio=ratio, test_years=("2021",),
            )
            module = ClimateCausalDataModule(config)
            module.setup()
            self.assertEqual(
                [len(module.train_dataset), len(module.val_dataset), len(module.test_dataset)],
                expected,
            )
            for name in ("train", "val", "test"):
                selected, full = _evaluation_dataset(
                    {"data_config": asdict(config)}, "era5-low", "u", self.root, name,
                )
                self.assertEqual(len(selected), expected[("train", "val", "test").index(name)])

    def test_rejects_invalid_or_conflicting_ratios(self):
        for ratios in ((6, 2), (6, 0, 2), (-1, 2, 2), (float("nan"), 2, 2),
                       (float("inf"), 2, 2)):
            with self.subTest(ratios=ratios), self.assertRaises(ValueError):
                replace(self.config, split_ratios=ratios)
        for field, value in (("train_years", ("2020",)), ("val_years", ("2021",)),
                             ("test_years", ("2021",)), ("train_ratio", 0.6),
                             ("split_seed", None)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(self.config, **{field: value})
        module = ClimateCausalDataModule(replace(self.config, split_ratios=(98, 1, 1)))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            module.setup("fit")

    def test_cli_does_not_inject_year_presets(self):
        args = build_parser().parse_args([
            "--dataset", "era5-high", "--data-root", str(self.root),
            "--ablation", "pw", "--split-ratios", "6", "2", "2",
        ])
        _apply_dataset_split_defaults(args)
        self.assertEqual(args.split_ratios, [6, 2, 2])
        self.assertIsNone(args.train_years)
        self.assertIsNone(args.val_years)
        self.assertIsNone(args.train_ratio)


if __name__ == "__main__":
    unittest.main()
