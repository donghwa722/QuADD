"""Check command routing without loading parameters or running any circuit."""
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.__main__ import main


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.train = self.enterContext(patch("experiments.runner.train", autospec=True))
        self.evaluate = self.enterContext(patch("experiments.runner.evaluate", autospec=True))
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(directory))
        self.enterContext(redirect_stdout(StringIO()))

    def test_preview_output_paths_without_writing(self):
        for args, filename in (
            (["train", "direct"], "direct.npz"),
            (["evaluate", "thermal-full"], "thermal-full-grid-paper.json"),
            (["evaluate", "thermal-full", "--weights", "fit.npz"], "thermal-full-grid-local.json"),
            (["evaluate", "thermal-full", "--weights", "fit.npz", "--intervention", "dephasing"],
             "thermal-full-grid-dephasing-local.json"),
            (["evaluate", "collision-full-0", "--intervention", "pooling"],
             "collision-full-0-heldout-pooling-paper.json"),
        ):
            with self.subTest(args=args), redirect_stdout(StringIO()) as text:
                main([*args, "--dry-run"])
                self.assertIn(filename, text.getvalue())
        self.assertFalse(Path("runs").exists())
        self.train.assert_not_called()
        self.evaluate.assert_not_called()

    def test_train_then_evaluate_local_weights(self):
        weights = Path("fits/local.npz")
        main(["train", "collision-4q", "--out", str(weights)])
        self.train.assert_called_once_with("collision-4q", weights)
        weights.touch()  # Stand in for the archive the trainer would write.

        main(["evaluate", "collision-4q", "--weights", str(weights), "--split", "pairs",
              "--accelerated", "--intervention", "pooling"])
        output = Path("runs/collision-4q-pairs-pooling-local.json")
        self.evaluate.assert_called_once_with("collision-4q", "pairs", output, weights,
                                              True, intervention="pooling")

    def assert_rejected(self, *args):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            main(list(args))
        self.assertEqual(error.exception.code, 2)
        self.train.assert_not_called()
        self.evaluate.assert_not_called()

    def test_reject_invalid_evaluations_before_creating_output(self):
        for args in (
            ("direct", "--weights", "absent.npz"),
            ("direct", "--intervention", "pooling"),
            ("collision-full-0", "--split", "pairs", "--intervention", "pooling"),
            ("thermal-dephased", "--intervention", "dephasing"),
            ("dephasing-full", "--accelerated"),
        ):
            with self.subTest(args=args):
                self.assert_rejected("evaluate", *args)
        self.assertFalse(Path("runs").exists())

    def test_protect_existing_output_and_dangling_symlink(self):
        Path("fit.npz").write_bytes(b"original")
        Path("scores.json").symlink_to("absent.json")
        self.assert_rejected("train", "direct", "--out", "fit.npz")
        self.assert_rejected("evaluate", "direct", "--out", "scores.json")
        self.assertEqual(Path("fit.npz").read_bytes(), b"original")
        self.assertTrue(Path("scores.json").is_symlink())
        self.assertFalse(Path("absent.json").exists())
