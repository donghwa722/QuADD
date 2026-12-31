"""Opt-in four-qubit checks against PyTorch and two recorded paths."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiments import collision
from quadd import build_model, load_model
from quadd.accelerated import full_query_update, stage
from quadd.losses import finite_loss, target_geometry

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "phase-plus-4q-reference.npz"


@unittest.skipUnless(os.environ.get("QUADD_TEST_NATIVE") == "1",
                     "build the CPU extension and set QUADD_TEST_NATIVE=1")
class AcceleratedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def check_gradients(self, t):
        reference = build_model("collision-4q")
        native = build_model("collision-4q", accelerated=True)
        native.load_state_dict(reference.state_dict(), strict=True)
        reference.activate_stage(t)
        active = native.activate_stage(t)

        # Use the same two recorded input groups for each of two distinct queries.
        # No prefix sampling is needed. R6 starts from two identical copies of I/d.
        with np.load(REFERENCE, allow_pickle=False) as archive:
            index = archive["times"].tolist().index(t)
            rho = torch.from_numpy(archive["states"][index])
            z = torch.from_numpy(archive["ancilla_kets"][index])
        self.assertEqual(torch.equal(rho[0], rho[1]), t == 6)
        queries = collision.training_queries(4)
        batches = []
        for key in ("train_000", "train_001"):
            q = queries[key]
            target = collision.target_ensemble(q).forward_levels(reference.forward_schedule)[t - 1]
            batches.append((q, rho, z, target, target_geometry(target)))

        # Accumulate independent PyTorch gradients, freeing each graph in turn.
        expected = 0.0
        for q, states, ancillas, target, geometry in batches:
            out = reference.reverse_instrument(states, q, t, ancilla_kets=ancillas)
            loss = finite_loss(out.states, out.probabilities, target, geometry=geometry)["value"]
            expected += float(loss.detach()) / len(batches)
            (loss / len(batches)).backward()

        # Run the production gradient reduction with a no-op optimizer step.
        optimizer = SimpleNamespace(param_groups=[{"params": active}],
                                    zero_grad=native.zero_grad, step=Mock())
        with patch.object(stage, "prepare_stage", wraps=stage.prepare_stage) as prepare:
            actual = full_query_update(native, t, batches, optimizer, query_workers=1)
        self.assertEqual(prepare.call_count, 0 if t == 1 else 1)
        optimizer.step.assert_called_once_with()
        self.assertAlmostEqual(actual, expected, delta=1e-10)

        params = dict(native.named_parameters())
        self.assertEqual(params.keys(), dict(reference.named_parameters()).keys())
        max_error = 0.0
        for name, ref in reference.named_parameters():
            param = params[name]
            with self.subTest(parameter=name):
                self.assertEqual(param.requires_grad, ref.requires_grad)
                torch.testing.assert_close(param, ref, atol=0, rtol=0)
                if not ref.requires_grad:
                    self.assertIsNone(param.grad)
                    continue
                self.assertIsNotNone(ref.grad)
                self.assertIsNotNone(param.grad)
                torch.testing.assert_close(param.grad, ref.grad, atol=1e-10, rtol=1e-8)
                max_error = max(max_error, float((param.grad - ref.grad).abs().max()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 1e-10 for p in active))
        print(f"R{t} absolute loss difference {abs(actual - expected):.3g}, "
              f"max absolute gradient difference {max_error:.3g}")

    def test_r6_common_input_gradients(self):
        self.check_gradients(6)

    def test_r3_shared_attention_gradients(self):
        self.check_gradients(3)

    def test_r1_bypass_gradients(self):
        self.check_gradients(1)

    @torch.no_grad()
    def test_two_fixed_paths(self):
        model = load_model("collision-4q", accelerated=True)
        self.assertEqual(model.gate_workers, 1)
        point = next(p for p in collision.test_queries(4, "opposite") if p.key == "phase_plus")
        with np.load(REFERENCE, allow_pickle=False) as archive:
            ref = {k: torch.from_numpy(archive[k]) for k in archive.files}
        self.assertEqual(ref["states"].shape, (7, 2, 16, 16))
        self.assertEqual(ref["times"].tolist(), [6, 5, 4, 3, 2, 1])
        path = model.generate(point.ket, count=2, ancilla_kets=ref["ancilla_kets"],
                              uniforms=ref["uniforms"])
        for field in ("times", "outcomes", "ancilla_kets", "uniforms"):
            torch.testing.assert_close(getattr(path, field), ref[field], rtol=0, atol=0)
        for field in ("states", "probabilities"):
            values = getattr(path, field)
            reference = ref[field]
            torch.testing.assert_close(values, reference, rtol=0, atol=1e-10)
            errors = (values[-6:] - reference[-6:]).abs().flatten(1).amax(1)
            print(f"{field} max absolute difference R6 to R1", *map("{:.3g}".format, errors.tolist()))
