"""Check paired reporting on synthetic scores without loading a fitted circuit."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from experiments import collision, pairs


def _record(point, own, swapped, prediction=None, truth=None):
    scores = dict(matching_fidelity=own, swapped=swapped)
    if prediction is not None:
        scores["agreement"] = {"XX_XZ": {"agreement_same": prediction}}
        scores["target_agreement"] = {"XX_XZ": {"agreement_same": truth}}
    return dict(samples=point.count, scores=scores)


class PairTests(unittest.TestCase):
    def setUp(self):
        targets = patch.object(pairs, "target_ensemble", return_value=None)
        ceilings = patch.object(pairs, "common_fidelity_ceiling", return_value=.75)
        self.enterContext(targets)
        self.enterContext(ceilings)

    def test_opposite_preserves_sign_and_separates_bound_from_point_estimate(self):
        p, m = collision.test_queries(2, "opposite")
        records = {p.key: _record(p, .76, .50, .45, .40),
                   m.key: _record(m, .76, .25, .55, .60)}
        result = pairs.summarize(records, [m, p], fit="collision-full-0", split="opposite")
        self.assertAlmostEqual(result["gap"], .76 - .375)
        self.assertEqual(result["above_common"], 1)
        self.assertAlmostEqual(result["score_lower95"], .76 - math.sqrt(math.log(20) / 8192))
        self.assertFalse(result["lower95_above_common"])
        self.assertNotIn("gap_ci95", result)
        agreement = result["agreement"]["XX_XZ"]
        self.assertAlmostEqual(agreement["plus_pct"], 45)
        self.assertAlmostEqual(agreement["minus_pct"], 55)
        self.assertAlmostEqual(agreement["agreement_mae_pp"], 5)

    def test_pair_ties_never_count_and_bootstrap_keeps_signs_together(self):
        for n, fit, seed in ((2, "collision-traced-1", [44001, 3, 1]),
                             (4, "collision-4q", 3270877671872597503)):
            with self.subTest(n=n):
                points = collision.test_queries(n, "pairs")
                records = {q.key: (_record(q, .75, .75) if q.key.endswith("_plus")
                                   else _record(q, .75, .25)) for q in points}
                result = pairs.summarize(records, points[::-1], fit=fit, split="pairs")
                self.assertEqual(result["both_own"], 0)
                self.assertEqual(result["above_common"], 0)
                self.assertEqual(result["gap_ci95"], [.25, .25])
                self.assertEqual(result["bootstrap"]["seed"], seed)
                self.assertNotIn("score_lower95", result)

    def test_target_counts_are_averaged_after_comparison_in_each_repetition(self):
        points = collision.test_queries(2, "pairs")
        with patch.object(pairs, "_target_scores", return_value=np.tile([.5, 1.], 50)) as draws:
            result = pairs.target_reference(points[::-1])
        self.assertEqual(draws.call_count, 64)
        self.assertEqual(draws.call_args_list[0].args[-1], [20261224, 2, 0, 0])
        self.assertEqual(draws.call_args_list[-1].args[-1], [20261224, 2, 31, 1])
        self.assertEqual(result["score"], .75)
        self.assertEqual(result["above_common"], 16)

    def test_missing_or_repeated_partner(self):
        p, m = collision.test_queries(2, "opposite")
        self.assertIs(pairs.partners([m, p])[m.key], p)
        for inputs in ([p], [p, m, p]):
            with self.assertRaises(ValueError):
                pairs.partners(inputs)
