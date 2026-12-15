"""Factor decomposition of the technical score: planted effects must be recovered, noise must not."""
import unittest

import numpy as np
import pandas as pd

import core
from scripts import validate_strategies as v

COL = v.cfg_col(*v.PRIMARY)
N_DATES, N_STOCKS = 36, 20


def world(effects: dict, seed=0, noise=0.02):
    """effects: {component key: per-period return gain for stocks that have it}."""
    rng = np.random.default_rng(seed)
    dates = [d.date().isoformat() for d in pd.bdate_range("2026-01-05", periods=N_DATES * 10)[::10]]
    rows = []
    for d in dates:
        for k in range(N_STOCKS):
            row = {"date": d, "code": f"{2000 + k}", "market": "上市"}
            ret = rng.normal(0.0, noise)
            for key in core.TECH_COMPONENT_LABELS:
                present = rng.random() < 0.4
                points = (-1 if key == "overextension" else 2) if present else 0
                row[f"c_{key}"] = points
                if present:
                    ret += effects.get(key, 0.0)
            row[COL] = ret
            rows.append(row)
    return pd.DataFrame(rows)


class DecompositionTests(unittest.TestCase):
    def test_planted_positive_effect_is_found_in_both_periods(self):
        dec = v.decompose(world({"near_10d_high": 0.03}))
        e = dec["components"]["near_10d_high"]
        self.assertGreater(e["討論期"]["ci_low"], 0)
        self.assertGreater(e["保留期"]["ci_low"], 0)
        self.assertEqual(e["consistency"], v.decomposition_label(e["討論期"], e["保留期"]))
        self.assertIn("正向", e["consistency"])

    def test_pure_noise_is_not_called_an_edge(self):
        dec = v.decompose(world({}, seed=1))
        for key, e in dec["components"].items():
            self.assertNotIn("正向", e["consistency"], key)
            self.assertNotIn("反向", e["consistency"], key)

    def test_wrong_direction_effect_is_reported_as_adverse(self):
        dec = v.decompose(world({"trend_alignment": -0.03}))
        e = dec["components"]["trend_alignment"]
        self.assertLess(e["討論期"]["ci_high"], 0)
        self.assertIn("反向", e["consistency"])

    def test_penalty_component_is_credited_when_it_really_hurts(self):
        # holders of the overextension penalty do worse -> the penalty is justified -> positive edge
        dec = v.decompose(world({"overextension": -0.03}))
        e = dec["components"]["overextension"]
        self.assertGreater(e["討論期"]["ci_low"], 0)
        self.assertIn("正向", e["consistency"])

    def test_penalty_component_that_does_not_hurt_is_not_credited(self):
        dec = v.decompose(world({"overextension": +0.03}))
        self.assertIn("反向", dec["components"]["overextension"]["consistency"])

    def test_effect_only_in_discovery_period_is_not_called_consistent(self):
        obs = world({"recent_surge": 0.03})
        late = obs["date"] >= sorted(obs["date"].unique())[N_DATES * 2 // 3]
        # remove the planted gain from the holdout period
        rng = np.random.default_rng(5)
        obs.loc[late, COL] = rng.normal(0, 0.02, late.sum())
        e = v.decompose(obs)["components"]["recent_surge"]
        self.assertGreater(e["討論期"]["ci_low"], 0)
        self.assertNotIn("正向", e["consistency"])

    def test_split_is_chronological_disjoint_and_fixed_before_looking(self):
        obs = world({})
        dec = v.decompose(obs)
        disc, hold = dec["split"]["討論期"], dec["split"]["保留期"]
        self.assertLess(disc[1], hold[0], "holdout must come strictly after discovery")
        self.assertEqual(disc[2] + hold[2], N_DATES)
        self.assertEqual(hold[2], round(N_DATES * v.HOLDOUT_FRACTION))
        # the split must not depend on returns
        shuffled = obs.copy()
        shuffled[COL] = np.random.default_rng(9).permutation(shuffled[COL].to_numpy())
        self.assertEqual(v.decompose(shuffled)["split"], dec["split"])

    def test_dates_with_too_few_stocks_in_a_group_are_skipped(self):
        obs = world({"near_10d_high": 0.03})
        # on the first 5 dates only 2 stocks have the component -> those dates contribute nothing
        first = sorted(obs["date"].unique())[:5]
        for d in first:
            day = obs[obs["date"] == d].index
            obs.loc[day, "c_near_10d_high"] = 0
            obs.loc[day[:v.MIN_GROUP - 1], "c_near_10d_high"] = 2
        e = v.decompose(obs)["components"]["near_10d_high"]
        self.assertEqual(e["討論期"]["n"], round(N_DATES * (1 - v.HOLDOUT_FRACTION)) - 5)

    def test_too_few_dates_reports_insufficient_sample(self):
        obs = world({}).query("date <= '2026-01-20'")
        dec = v.decompose(obs)
        self.assertTrue(all(e["consistency"] == "樣本不足" for e in dec["components"].values()))

    def test_expected_direction_matches_the_sign_of_the_scores(self):
        self.assertEqual(set(v.EXPECTED_DIRECTION), set(core.TECH_COMPONENT_LABELS))
        from tests.test_tech_components import random_frame
        signs = {}
        for seed in range(300):
            a = core.compute_technical_analysis(random_frame(seed), vol_multiplier=2.0,
                                                as_of=pd.Timestamp("2026-12-04"))
            for key, pts, _ in core.technical_signal_components(a):
                signs.setdefault(key, set()).add(1.0 if pts > 0 else -1.0)
        for key, seen in signs.items():
            self.assertEqual(seen, {v.EXPECTED_DIRECTION[key]}, key)

    def test_report_contains_the_section_and_the_caveats(self):
        dec = v.decompose(world({"near_10d_high": 0.03}))
        text = "\n".join(v.render_decomposition(dec))
        for needle in ("技術面分數拆解", "討論期", "保留期", "不改變現行排名", "5 個項目"):
            self.assertIn(needle, text)
        for label in core.TECH_COMPONENT_LABELS.values():
            self.assertIn(label, text)

    def test_pipeline_records_components_that_sum_to_the_tech_score(self):
        from tests.test_validate_strategies import make_world
        frames, meta, cal, results = make_world()
        signal_dates = v.choose_signal_dates(cal)
        obs, _, _ = v.build_observations(frames, meta, cal, signal_dates, results)
        self.assertFalse(obs.empty)
        cols = [f"c_{k}" for k in core.TECH_COMPONENT_LABELS]
        self.assertTrue((obs[cols].sum(axis=1) == obs["tech"]).all())


if __name__ == "__main__":
    unittest.main()
