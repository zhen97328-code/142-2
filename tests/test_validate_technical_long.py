"""Long-history technical validation: point-in-time universe, regimes, verdict rules, no look-ahead."""
import unittest

import numpy as np
import pandas as pd

import core
from scripts import validate_technical_long as L
from scripts import validate_strategies as v
from tests.test_tech_components import random_frame

N_BARS = 520


def world(n_stocks=30, seed=0, late_surge_code=None):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2023-01-02", periods=N_BARS)
    frames, meta = {}, {}
    for k in range(n_stocks):
        code = f"{2000 + k}"
        close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, N_BARS)))
        opn = close * (1 + rng.normal(0, 0.005, N_BARS))
        volume = rng.integers(700_000, 1_400_000, N_BARS).astype(float)
        if code == late_surge_code:
            volume[N_BARS // 2:] *= 200          # becomes by far the most traded only in the second half
        frames[code] = pd.DataFrame({"Open": opn, "High": np.maximum(opn, close) * 1.004,
                                     "Low": np.minimum(opn, close) * 0.996, "Close": close,
                                     "Volume": volume}, index=index)
        meta[code] = {"market": "上市" if k % 2 == 0 else "上櫃", "symbol": code}
    return frames, meta, index


def index_series(index, drift):
    return pd.Series(1000 * np.exp(np.cumsum(drift)), index=index)


class RegimeTests(unittest.TestCase):
    def test_rising_index_is_bull_and_falling_is_weak_after_the_warmup(self):
        index = pd.bdate_range("2023-01-02", periods=400)
        up = L.regime_series(index_series(index, np.full(400, 0.002)))
        down = L.regime_series(index_series(index, np.full(400, -0.002)))
        self.assertTrue(up.iloc[:L.REGIME_MA - 1].isna().all(), "no label before a full average exists")
        self.assertEqual(set(up.dropna()), {L.BULL})
        self.assertEqual(set(down.dropna()), {L.WEAK})

    def test_regime_on_a_date_ignores_the_future(self):
        index = pd.bdate_range("2023-01-02", periods=500)
        rng = np.random.default_rng(1)
        base = index_series(index, rng.normal(0, 0.01, 500))
        altered = base.copy()
        altered.iloc[300:] *= 5.0
        a, b = L.regime_series(base), L.regime_series(altered)
        pd.testing.assert_series_equal(a.iloc[:300], b.iloc[:300])


class TechTailEquivalenceTests(unittest.TestCase):
    def test_tail_slice_gives_the_same_score_as_the_full_history(self):
        checked = 0
        for seed in range(60):
            frame = random_frame(seed, rows=400)
            full = v.tech_features(frame)
            tail = v.tech_features(frame.iloc[-L.TAIL_BARS:])
            self.assertEqual(full[0], tail[0], f"seed {seed}")
            self.assertEqual(full[2], tail[2], f"seed {seed}")
            self.assertAlmostEqual(full[1], tail[1], places=6)
            checked += 1
        self.assertEqual(checked, 60)


class PointInTimeUniverseTests(unittest.TestCase):
    def build(self, frames, meta, index, regimes):
        cal = [d.date() for d in index]
        signal_dates = v.choose_signal_dates(cal)
        return L.build_observations_long(frames, meta, cal, signal_dates, L.turnover_table(frames), regimes)

    def regimes(self, index):
        return pd.Series(L.BULL, index=index)

    def test_a_stock_only_enters_the_top_ranks_after_its_volume_surge(self):
        frames, meta, index = world(late_surge_code="2007")
        obs, _ = self.build(frames, meta, index, self.regimes(index))
        surge_day = index[N_BARS // 2]
        early = obs[(obs["code"] == "2007") & (pd.to_datetime(obs["date"]) < surge_day)]
        late = obs[(obs["code"] == "2007") & (pd.to_datetime(obs["date"]) > surge_day + pd.Timedelta(days=60))]
        self.assertGreater(early["rank"].min(), 3, "before the surge it must not be ranked on future volume")
        self.assertEqual(late["rank"].max(), 1, "once its 20-day turnover is huge it ranks first")

    def test_observations_do_not_change_when_future_prices_change(self):
        frames, meta, index = world(seed=3)
        full, _ = self.build(frames, meta, index, self.regimes(index))
        cut = 300
        altered = {c: f.copy() for c, f in frames.items()}
        for f in altered.values():
            f.iloc[cut:, :4] *= 3.0                    # scramble everything after bar `cut`
            f.iloc[cut:, 4] *= 9.0
        changed, _ = self.build(altered, meta, index, self.regimes(index))
        horizon_guard = index[cut - max(v.HORIZONS) - 1]
        before = lambda o: o[pd.to_datetime(o["date"]) <= horizon_guard].reset_index(drop=True)
        cols = ["date", "code", "rank", "tech"] + [f"c_{k}" for k in core.TECH_COMPONENT_LABELS]
        pd.testing.assert_frame_equal(before(full)[cols], before(changed)[cols])
        # and the realised returns, which legitimately use later bars, *do* differ somewhere
        late = lambda o: o[pd.to_datetime(o["date"]) > horizon_guard]
        self.assertFalse(late(full)[v.cfg_col(10, None)].equals(late(changed)[v.cfg_col(10, None)]))

    def test_every_row_carries_a_regime_and_rank_within_bounds(self):
        frames, meta, index = world()
        obs, _ = self.build(frames, meta, index, self.regimes(index))
        self.assertFalse(obs.empty)
        self.assertTrue(obs["rank"].between(1, L.MAX_RANK).all())
        self.assertEqual(set(obs["regime"]), {L.BULL})

    def test_dates_without_a_regime_label_are_dropped_and_reported(self):
        frames, meta, index = world()
        regimes = pd.Series(L.BULL, index=index)
        regimes.iloc[:200] = np.nan
        obs, exclusions = self.build(frames, meta, index, regimes)
        self.assertTrue((pd.to_datetime(obs["date"]) >= index[200]).all())
        self.assertIn("指數歷史不足以判斷多頭/弱勢的日期", exclusions)

    def test_thin_dates_are_removed_whole(self):
        frames, meta, index = world(n_stocks=6)         # fewer than MIN_ELIGIBLE_PER_DATE stocks
        obs, exclusions = self.build(frames, meta, index, self.regimes(index))
        self.assertTrue(obs.empty)
        self.assertTrue(any("合格股票少於" in k for k in exclusions))


def planted(effect_by_regime, n_dates=80, n_stocks=20, seed=0, noise=0.01):
    """Observations where the technical score predicts the forward return by a planted amount."""
    rng = np.random.default_rng(seed)
    dates = [d.date().isoformat() for d in pd.bdate_range("2021-01-04", periods=n_dates * 10)[::10]]
    rows = []
    for i, d in enumerate(dates):
        regime = L.BULL if i % 2 == 0 else L.WEAK
        for k in range(n_stocks):
            tech = int(rng.integers(-1, 6))
            ret = rng.normal(0, noise) + effect_by_regime[regime] * tech
            row = {"date": d, "code": f"{2000 + k}", "market": "上市", "rank": k + 1, "regime": regime, "tech": tech,
                   **{f"c_{key}": 0 for key in core.TECH_COMPONENT_LABELS}}
            for horizon, stop in v.CONFIGS:
                row[v.cfg_col(horizon, stop)] = ret
            rows.append(row)
    return pd.DataFrame(rows)


class VerdictTests(unittest.TestCase):
    def verdict(self, obs):
        return L.verdict_long(L.evaluate_long(obs))[0]

    def test_edge_in_both_regimes_is_supported(self):
        self.assertEqual(self.verdict(planted({L.BULL: 0.004, L.WEAK: 0.004})), "有證據支持")

    def test_edge_only_in_bull_markets_is_not_supported(self):
        label, why = L.verdict_long(L.evaluate_long(planted({L.BULL: 0.01, L.WEAK: -0.0005})))
        self.assertNotEqual(label, "有證據支持")

    def test_pure_noise_is_inconclusive(self):
        self.assertEqual(self.verdict(planted({L.BULL: 0.0, L.WEAK: 0.0}, seed=4)), "證據不足")

    def test_adverse_score_is_reported_as_worse(self):
        self.assertEqual(self.verdict(planted({L.BULL: -0.004, L.WEAK: -0.004})), "較差")

    def test_too_few_periods_in_one_regime_cannot_support(self):
        obs = planted({L.BULL: 0.004, L.WEAK: 0.004})
        weak_dates = sorted(obs.loc[obs["regime"] == L.WEAK, "date"].unique())[L.MIN_REGIME_PERIODS - 3:]
        obs = obs[~obs["date"].isin(weak_dates)]
        label, why = L.verdict_long(L.evaluate_long(obs))
        self.assertEqual(label, "證據不足")
        self.assertIn("期數少於", why)

    def test_universe_size_filter_is_applied(self):
        obs = planted({L.BULL: 0.0, L.WEAK: 0.0})
        small = L.evaluate_long(obs, top=5)
        full = L.evaluate_long(obs, top=20)
        self.assertEqual(small[v.PRIMARY]["summaries"]["全樣本平均"]["periods"],
                         full[v.PRIMARY]["summaries"]["全樣本平均"]["periods"])
        self.assertFalse(small[v.PRIMARY]["series"]["全樣本平均"].equals(full[v.PRIMARY]["series"]["全樣本平均"]))

    def test_regime_and_year_splits_cover_every_period(self):
        r = L.evaluate_long(planted({L.BULL: 0.002, L.WEAK: 0.002}))[v.PRIMARY]
        self.assertEqual(sum(r["regime_counts"].values()), r["diff"]["n"])
        self.assertEqual(sum(b["n"] for b in r["by_year"].values()), r["diff"]["n"])


class ReportTests(unittest.TestCase):
    def test_report_contains_sections_and_limitations(self):
        obs = planted({L.BULL: 0.002, L.WEAK: 0.002})
        result = L.evaluate_long(obs)
        sens = {n: L.evaluate_long(obs, n) for n in (5, 10, 20)}
        ctx = {"generated": "2026-12-15", "candidates_requested": 30, "candidates_used": 28,
               "dropped_text": "無", "n_signal_dates": 80, "n_obs": len(obs), "first_date": "a", "last_date": "b",
               "exclusions": {}}
        text = L.render_report(ctx, result, sens, v.decompose(obs))
        for needle in ("結論：技術面分數", "多頭", "弱勢", "逐年", "存活者偏差", "法人分數", "事先固定",
                       "技術面分數拆解", "母體大小敏感度"):
            self.assertIn(needle, text)


class SeriesPayloadTests(unittest.TestCase):
    def payload(self, effects):
        import json
        obs = planted(effects)
        result = L.evaluate_long(obs)
        sens = {n: L.evaluate_long(obs, n) for n in (5, 10, 20)}
        ctx = {"generated": "2026-12-15 10:00", "candidates_requested": 30, "candidates_used": 28,
               "dropped_text": "無", "n_signal_dates": 80, "n_obs": len(obs), "first_date": "a", "last_date": "b",
               "exclusions": {}}
        payload = L.series_payload(ctx, result, sens)
        return payload, result, json.loads(json.dumps(payload, allow_nan=False))   # must be strict JSON

    def test_payload_is_strict_json_and_matches_the_report_numbers(self):
        payload, result, loaded = self.payload({L.BULL: 0.002, L.WEAK: -0.002})
        primary = result[v.PRIMARY]
        self.assertEqual(loaded["verdict"], L.verdict_long(result)[0])
        self.assertEqual(len(loaded["dates"]), len(primary["series"]))
        self.assertEqual(loaded["returns"]["S0 技術面"], [float(x) for x in primary["series"]["S0 技術面"]])
        self.assertAlmostEqual(loaded["diff"]["mean"], primary["diff"]["mean"])
        self.assertEqual(loaded["by_regime"][L.WEAK]["periods"], primary["regime_counts"][L.WEAK])

    def test_regime_labels_line_up_with_the_dates(self):
        _, _, loaded = self.payload({L.BULL: 0.0, L.WEAK: 0.0})
        self.assertEqual(set(loaded["regime"]), {L.BULL, L.WEAK})
        self.assertEqual(len(loaded["regime"]), len(loaded["dates"]))
        # planted(): even-numbered signal dates are bull, odd are weak
        self.assertEqual(loaded["regime"][:2], [L.BULL, L.WEAK])

    def test_unfavourable_verdict_is_carried_through(self):
        _, _, loaded = self.payload({L.BULL: -0.004, L.WEAK: -0.004})
        self.assertEqual(loaded["verdict"], "較差")
        self.assertLess(loaded["diff"]["ci_high"], 0)

    def test_payload_loads_with_the_app_loader_and_broken_files_do_not(self):
        import json, os, tempfile
        _, _, loaded = self.payload({L.BULL: 0.002, L.WEAK: 0.002})
        with tempfile.TemporaryDirectory() as d:
            good = os.path.join(d, "good.json")
            json.dump(loaded, open(good, "w"), ensure_ascii=False)
            self.assertIsNotNone(core.load_validation_series(good))
            bad = dict(loaded, regime=loaded["regime"][:-1])
            badp = os.path.join(d, "bad.json")
            json.dump(bad, open(badp, "w"), ensure_ascii=False)
            self.assertIsNone(core.load_validation_series(badp))
            self.assertIsNone(core.load_validation_series(os.path.join(d, "missing.json")))
            open(os.path.join(d, "junk.json"), "w").write("{not json")
            self.assertIsNone(core.load_validation_series(os.path.join(d, "junk.json")))


if __name__ == "__main__":
    unittest.main()
