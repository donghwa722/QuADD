"""Synthetic instrument records only. No checkpoint or fitted circuit is needed."""
from types import SimpleNamespace
import unittest

import torch

from experiments import interventions
from quadd.states import COMPLEX, _instrument


class InterventionTests(unittest.TestCase):
    def test_pool_before_normalizing_and_keep_m(self):
        labels = [(-1, -1, -1, j) for j in range(8)]
        raw = torch.zeros((1, 8, 4, 4), dtype=COMPLEX)
        raw[0, 0, 0, 0] = .5                 # m=0
        raw[0, 4, 1, 1] = .125               # m=1, j=0
        raw[0, 7, 2, 2] = .375               # m=1, j=3
        branches = _instrument(raw, labels)
        record = torch.tensor([labels[7]])
        pooled = interventions._condition(branches, record, True)
        self.assertEqual(pooled[0].diag().tolist(), [0, .25, .75, 0])
        self.assertEqual(record.tolist(), [list(labels[7])])
        fine = interventions._condition(branches, record, False)
        self.assertEqual(fine[0].diag().tolist(), [0, 0, 1, 0])

    def test_later_visible_outcomes_update_the_hidden_mixture(self):
        labels = [(-1, -1, -1, j) for j in range(8)]
        eye = torch.eye(4, dtype=COMPLEX)
        left, right = eye[0].diag(), eye[1].diag()

        def step(rho, ket, stage, *, ancilla_kets):
            raw = rho.new_zeros((1, 8, 4, 4))
            if stage == 2:
                raw[0, 0], raw[0, 1] = left / 2, right / 2
            else:
                # The visible ancilla result m=0 is three times as likely
                # from the right component, even with the query bits hidden.
                raw[0, 0] = rho[0] @ (.25 * left + .75 * right)
                raw[0, 4] = rho[0] - raw[0, 0]
            return _instrument(raw, labels)

        path = SimpleNamespace(times=torch.tensor([2, 1]), ancilla_kets=[None, None],
                               outcomes=torch.tensor([[labels[0]], [labels[0]]]),
                               states=[left[None], left[None]], final=left[None])
        result = interventions._two_qubit(SimpleNamespace(reverse_instrument=step), None, path)
        for arm in ("pool_R2", "pool_all"):
            self.assertEqual(result[arm][0].diag().tolist(), [.25, .75, 0, 0])
        torch.testing.assert_close(result["pool_R1"], result["retained"])

    def test_dephasing_mixes_joint_outputs_within_each_beta(self):
        labels = [(0, beta, ell) for beta in range(2) for ell in range(2)]
        raw = torch.zeros((4, 2, 2), dtype=COMPLEX)
        raw[0, 0, 0], raw[1, 1, 1], raw[2, 0, 0] = .125, .375, .5
        coherent = _instrument(raw, labels)
        model = SimpleNamespace(attention=lambda *args: coherent, reference_count=2)
        for eta in interventions.ETAS:
            mixed = interventions._attention(model, eta, None, None, 2)
            self.assertEqual(mixed.outcomes, tuple(labels))
            for j in range(4):
                expected = (1 - eta / 2) * raw[j] + eta / 2 * raw[j ^ 1]
                torch.testing.assert_close(mixed.unnormalized[j], expected)
