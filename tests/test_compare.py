"""Check Table 3 using archived scores and synthetic evaluation records."""
import csv
from dataclasses import replace
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiments import collision, compare, runner


class HaarScoresTests(unittest.TestCase):
    def test_paired_interval_and_means(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "results/collision-haar-fidelity.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(tuple(row["query"] for row in rows), compare.HAAR)
        archived = json.loads((root / "data/scores.json").read_text(encoding="utf-8"))["attention"]
        scores = {}
        for arm in compare.ARMS:
            name = arm.lower()
            scores[arm] = []
            for i, seed in enumerate(("0", "100000", "200000")):
                values = [float(row[f"{name}_{i}"]) for row in rows]
                scores[arm].append(values)
                self.assertAlmostEqual(fmean(values), archived["by_seed"][seed][name]["F"])
            overall = fmean(fmean(values) for values in scores[arm])
            self.assertAlmostEqual(overall, archived["overall"][name]["F"])

        contrast = compare._contrast(scores)
        self.assertAlmostEqual(contrast["mean"], 0.15093194292805015)
        self.assertAlmostEqual(contrast["ci95"][0], 0.14597964561807789)
        self.assertAlmostEqual(contrast["ci95"][1], 0.1557604308810259)


class PairingTests(unittest.TestCase):
    def test_digest_binds_ket_seeds_and_actual_draws(self):
        ket = torch.tensor([1, 0, 0, 0], dtype=torch.complex128)
        point = collision.TestInput("environment_000", ket, 1, 10, 20)
        z = torch.tensor([[[1, 0]]], dtype=torch.complex128)
        u = torch.tensor([[.25]], dtype=torch.float64)
        digest = runner._draw_digest(point, z, u)
        for changed in (replace(point, ket=ket.flip(0)), replace(point, ancilla=11),
                        replace(point, outcome=21)):
            self.assertNotEqual(digest, runner._draw_digest(changed, z, u))
        self.assertNotEqual(digest, runner._draw_digest(point, z.flip(-1), u))
        self.assertNotEqual(digest, runner._draw_digest(point, z, 1 - u))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(compare, "_contrast", return_value={}))
        self.fits = json.loads(compare.INDEX.read_text(encoding="utf-8"))["fits"]
        inputs = json.loads((compare.INDEX.parents[1] / "inputs.json").read_text(encoding="utf-8"))
        self.pairings = {"additional": "a" * 64, "opposite": "b" * 64}
        self.panels = {k: inputs["2"][k] for k in ("additional", "opposite")}

    def write(self, split, fit="collision-full-0", source="paper", **changes):
        digest = self.fits[fit]["sha256"] if source == "paper" else "d" * 64
        records = {k: dict(samples=v["count"], scores=dict(matching_fidelity=.5))
                   for k, v in self.panels[split].items()}
        data = dict(fit=fit, split=split, inputs=records, weights_source=source,
                    weights_sha256=digest, pairing_sha256=self.pairings[split])
        if split == "opposite":
            agreement = dict(plus_pct=60, minus_pct=40, target_plus_pct=60,
                             target_minus_pct=40, agreement_mae_pp=0)
            data["paired"] = dict(gap=.1, agreement=dict(XX_XZ=agreement))
        data.update(changes)
        path = self.runs / f"{fit}-{split}-{source}.json"
        path.write_text(json.dumps(data), encoding="utf-8")

    def write_all(self, source):
        for run in range(3):
            for arm in compare.ARMS:
                for split in self.panels:
                    self.write(split, f"collision-{arm.lower()}-{run}", source)

    def test_reject_incomplete_or_inconsistent_evaluations(self):
        self.write("opposite")
        for error, changes in (
            ("64 inputs", {"inputs": {}}),
            ("pairing_sha256", {"pairing_sha256": "invalid"}),
            ("weights across splits", {"weights_sha256": self.fits["collision-full-1"]["sha256"]}),
        ):
            with self.subTest(error=error):
                self.write("additional", **changes)
                with self.assertRaisesRegex(ValueError, error):
                    compare.compare(self.runs)

    def test_match_each_split_across_arms_and_runs(self):
        for source in ("paper", "local"):
            with self.subTest(source=source):
                self.write_all(source)
                result = compare.compare(self.runs, source)
                self.assertEqual(result["pairing_sha256"], self.pairings)
                self.write("additional", "collision-bypass-0", source, pairing_sha256="c" * 64)
                with self.assertRaisesRegex(ValueError, "random streams.*additional"):
                    compare.compare(self.runs, source)
                self.write("additional", "collision-bypass-0", source)
                for fit in ("collision-full-2", "collision-bypass-2"):
                    self.write("opposite", fit, source, pairing_sha256="c" * 64)
                with self.assertRaisesRegex(ValueError, "random streams.*opposite"):
                    compare.compare(self.runs, source)
