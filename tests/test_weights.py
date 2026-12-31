"""Check published fits and local NPZ files without training or sampling."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import runner
from quadd import list_models, load_direct, load_model
from quadd.parameters import read_direct, read_state


class WeightTests(unittest.TestCase):
    fit = "collision-full-0"

    def assert_array(self, actual, expected, key):
        self.assertEqual(actual.dtype, expected.dtype, key)
        self.assertEqual(actual.shape, expected.shape, key)
        self.assertEqual(actual.tobytes(), expected.tobytes(), key)

    def assert_frozen_model(self, model, expected):
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        actual = model.state_dict()
        self.assertEqual(actual.keys(), expected.keys())
        self.assertEqual(actual["_extra_state"], expected["_extra_state"])
        for key, tensor in expected.items():
            if key != "_extra_state":
                self.assert_array(actual[key].numpy(), tensor.numpy(), key)

    def test_diffusion_fits(self):
        expected = {
            f"collision-{arm}-{run}"
            for arm in ("full", "bypass", "traced") for run in range(3)
        }
        expected.update({"collision-4q", "thermal-full", "thermal-bypass",
                         "thermal-deep-bypass", "thermal-dephased",
                         "dephasing-full", "dephasing-bypass"})
        self.assertEqual(set(list_models()), expected)
        for name in sorted(expected):
            with self.subTest(fit=name):
                self.assert_frozen_model(load_model(name), read_state(name))

    def test_direct_operator(self):
        operator, stored = load_direct(), read_direct()
        self.assertEqual(operator.shape, (16, 4))
        self.assertEqual(operator.dtype, torch.complex128)
        self.assertEqual(operator.real.tolist(), stored["operator_real"])
        self.assertEqual(operator.imag.tolist(), stored["operator_imag"])

    def setup_local_archive(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        for loader in ("load_model", "load_direct"):
            self.enterContext(patch.object(runner, loader, side_effect=AssertionError(loader)))
        return Path(self.enterContext(TemporaryDirectory())) / "local.npz"

    def write_diffusion(self, path):
        @torch.no_grad()
        def edit(model, *, on_update):
            # Change both a parameter and a persistent complex buffer.
            model.denoisers[0].angles.fill_(0.123456789012345)
            model.query_features[0].matrix[0, 0] = -1j

        with patch.object(runner.collision, "train", side_effect=edit) as train:
            runner.train(self.fit, path)
        train.assert_called_once()
        return train.call_args.args[0]

    def test_diffusion_round_trip(self):
        path = self.setup_local_archive()
        original = self.write_diffusion(path)
        restored = runner._restore(self.fit, path, accelerated=False)
        self.assertIsNot(restored, original)
        expected = original.state_dict()
        self.assert_frozen_model(restored, expected)
        with np.load(path, allow_pickle=False) as data:
            self.assertCountEqual(data.files, [*expected, "fit_id"])
            self.assertEqual(data["fit_id"].item(), self.fit)
            extra = expected.pop("_extra_state")
            self.assertEqual(json.loads(data["_extra_state"].item()), extra)
            for key, tensor in expected.items():
                self.assert_array(data[key], tensor.numpy(), key)

    def test_direct_round_trip_and_no_overwrite(self):
        path = self.setup_local_archive()
        operator = torch.eye(16, 4, dtype=torch.complex128)
        operator[0, 0] = .6 + .8j
        with (patch.object(runner.collision, "training_queries", return_value={}),
              patch.object(runner.direct, "fit", return_value=(operator, [{"value": 0.}])),
              redirect_stdout(StringIO())):
            runner.train("direct", path)
            with self.assertRaises(FileExistsError):
                runner.train("direct", path)
        with np.load(path, allow_pickle=False) as data:
            self.assertCountEqual(data.files, ["fit_id", "operator"])
            self.assertEqual(data["fit_id"].item(), "direct")
            self.assert_array(data["operator"], operator.numpy(), "operator")
        restored = runner._restore("direct", path, accelerated=False)
        self.assert_array(restored.numpy(), operator.numpy(), "operator")

    def test_reject_invalid_archive(self):
        path = self.setup_local_archive()
        self.write_diffusion(path)
        with np.load(path, allow_pickle=False) as data:
            fields = dict(data)
        for key, value, error, message in (
            ("fit_id", None, ValueError, self.fit),
            ("fit_id", "collision-full-1", ValueError, self.fit),
            ("_extra_state", "{}", ValueError, "architecture"),
            ("query_features.0.matrix", None, RuntimeError, r"query_features\.0\.matrix"),
        ):
            with self.subTest(key=key, value=value):
                invalid = fields.copy()
                if value is None:
                    del invalid[key]
                else:
                    invalid[key] = value
                np.savez(path, **invalid)
                with self.assertRaisesRegex(error, message):
                    runner._restore(self.fit, path, accelerated=False)
