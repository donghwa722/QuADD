"""Input validation and support handling without a fitted model or native extension."""
import unittest

import torch

from experiments.collision import target_ensemble
from quadd.accelerated.loss import finite_loss as accelerated_loss
from quadd.direct import _distances
from quadd.losses import _nearest_support, finite_loss, law_metrics, target_geometry
from quadd.states import COMPLEX, REAL, StateEnsemble, pure_density


class KetValidationTests(unittest.TestCase):
    def test_require_normalized_queries_and_batches(self):
        # Rounding to single precision makes the second ket miss the norm tolerance.
        batch = torch.tensor([[1., 0., 0., 0.], [.6, .8, 0., 0.]], dtype=torch.complex64)
        for prepare, kets in ((pure_density, batch), (target_ensemble, batch[1])):
            with self.subTest(function=prepare.__name__):
                with self.assertRaisesRegex(ValueError, "normalized kets"):
                    prepare(kets)
        batch = batch.to(COMPLEX)
        pure_density(batch / torch.linalg.vector_norm(batch, dim=-1, keepdim=True))


class SupportTests(unittest.TestCase):
    def test_zero_mass_at_generated_state_does_not_change_loss_or_gradients(self):
        # Three equidistant targets trigger the accelerated dense tie fallback.
        basis = torch.eye(4, dtype=COMPLEX).diag_embed()
        center = torch.eye(4, dtype=COMPLEX) / 4
        clean = StateEnsemble(basis[:3], [.5, .25, .25])
        padded = StateEnsemble(torch.cat((basis[:3], center[None])), [.5, .25, .25, 0.])
        self.assertEqual(target_geometry(padded), target_geometry(clean))
        scores = law_metrics(StateEnsemble(center[None], [1.]), padded)
        self.assertAlmostEqual(scores["nearest_hs"], .75 ** .5)
        self.assertAlmostEqual(scores["support_normalized_squared_hs"], .375)

        states = center.repeat(2, 1, 1, 1).requires_grad_()
        weights = torch.ones((2, 1), dtype=REAL, requires_grad=True)
        reference = finite_loss(states, weights, clean)
        expected = torch.autograd.grad(reference["value"], (states, weights))
        for loss in (finite_loss, accelerated_loss):
            with self.subTest(implementation=loss.__module__):
                terms = loss(states, weights, padded)
                torch.testing.assert_close(terms, reference)
                gradients = torch.autograd.grad(terms["value"], (states, weights))
                torch.testing.assert_close(gradients, expected)

    def test_direct_support_mask_is_per_query_and_keeps_tiny_positive_weights(self):
        states = torch.eye(4, dtype=COMPLEX).diag_embed().expand(2, -1, -1, -1)
        tiny = 2. ** -50
        weights = torch.tensor([[0., 1. - tiny, tiny, 0.], [.25] * 4], dtype=REAL)
        nearest = _nearest_support(_distances(states, states), weights)
        self.assertEqual(nearest.tolist(), [[2., 0., 0., 2.], [0.] * 4])
        target = StateEnsemble(states[0], weights[0])
        self.assertEqual(target_geometry(target)["separation_squared"], 2.)

    def test_zero_weight_cannot_supply_a_missing_scale(self):
        target = StateEnsemble(torch.eye(2, dtype=COMPLEX).diag_embed(), [1., 0.])
        with self.assertRaisesRegex(ValueError, "positive weight"):
            target_geometry(target)

        geometry = {"separation_squared": 2., "bandwidth_squared": 1.}
        states = target.states[1].repeat(2, 1, 1, 1)
        weights = torch.ones((2, 1), dtype=REAL)
        for loss in (finite_loss, accelerated_loss):
            terms = loss(states, weights, target, geometry=geometry)
            self.assertEqual(float(terms["support_normalized_squared_hs"]), 1.)
