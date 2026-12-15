"""The technical score is now built from named components; the total must not change."""
import unittest

import numpy as np
import pandas as pd

import core


def reference_score(a: dict) -> tuple[int, list[str]]:
    """The pre-refactor implementation, kept verbatim as the oracle."""
    latest = a["df"].iloc[-1]
    close = a["latest_close"]
    ma5, ma20 = float(latest["MA5"]), float(latest["MA20"])
    score, reasons = 0, []
    if close > ma20 and ma5 > ma20:
        score += 2
        reasons.append("多頭排列")
    if a["is_today_large_buy"]:
        score += 3
        reasons.append(f"放量收紅訊號({a['today_vol_ratio']:.1f}倍；非法人買超資料)")
    elif a["today_vol_ratio"] > 1.2 and close > float(latest["Open"]):
        score += 1
        reasons.append(f"量增收紅({a['today_vol_ratio']:.1f}倍)")
    n_recent = len(a["recent_large_buy"])
    if n_recent:
        score += min(n_recent, 2)
        reasons.append(f"近一月放量收紅{n_recent}次")
    if close >= a["prev_10_high"] * 0.98:
        score += 1
        reasons.append("逼近/突破10日高")
    gap = (close / ma20 - 1) * 100
    if gap > 12:
        score -= 1
        reasons.append(f"乖離20MA過大({gap:.0f}%)")
    return score, reasons


def random_frame(seed: int, rows: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.03, rows)))
    openp = close * (1 + rng.normal(0, 0.01, rows))
    volume = rng.lognormal(13.8, 0.6, rows)
    spikes = rng.random(rows) < 0.08
    volume[spikes] *= rng.uniform(2.5, 5, spikes.sum())
    index = pd.bdate_range(end="2026-12-04", periods=rows)
    return pd.DataFrame({"Open": openp, "High": np.maximum(close, openp) * 1.01,
                         "Low": np.minimum(close, openp) * 0.99, "Close": close,
                         "Volume": volume}, index=index)


class ComponentTests(unittest.TestCase):
    def analyses(self, n=400):
        for seed in range(n):
            yield core.compute_technical_analysis(random_frame(seed), vol_multiplier=2.0,
                                                  as_of=pd.Timestamp("2026-12-04"))

    def test_total_and_reasons_match_the_original_implementation(self):
        seen_scores = set()
        for a in self.analyses():
            self.assertEqual(core.technical_signal_score(a), reference_score(a))
            seen_scores.add(core.technical_signal_score(a)[0])
        self.assertGreaterEqual(len(seen_scores), 4, "random data should exercise several score levels")

    def test_every_component_is_exercised_by_the_random_data(self):
        seen = set()
        for a in self.analyses():
            seen |= {key for key, _, _ in core.technical_signal_components(a)}
        self.assertEqual(seen, set(core.TECH_COMPONENT_LABELS))

    def test_components_sum_to_the_total_and_use_known_keys(self):
        for a in self.analyses(100):
            parts = core.technical_signal_components(a)
            self.assertEqual(sum(p for _, p, _ in parts), core.technical_signal_score(a)[0])
            keys = [k for k, _, _ in parts]
            self.assertEqual(len(keys), len(set(keys)), "a component must appear at most once")
            self.assertTrue(set(keys) <= set(core.TECH_COMPONENT_LABELS))


class BreakdownFormatTests(unittest.TestCase):
    def test_breakdown_lists_nonzero_items_and_the_total(self):
        text = core.format_score_breakdown([("多頭排列", 2), ("乖離過大", -1), ("當日法人", 0)], 1)
        self.assertEqual(text, "多頭排列 +2、乖離過大 -1 → 合計 1")

    def test_empty_breakdown_is_explicit(self):
        self.assertEqual(core.format_score_breakdown([], 0), "無得分項目 → 合計 0")

    def test_every_component_key_has_a_short_label(self):
        self.assertEqual(set(core.TECH_COMPONENT_SHORT), set(core.TECH_COMPONENT_LABELS))

    def test_breakdown_numbers_match_the_technical_total_on_random_data(self):
        import re
        for seed in range(150):
            a = core.compute_technical_analysis(random_frame(seed), vol_multiplier=2.0,
                                                as_of=pd.Timestamp("2026-12-04"))
            parts = [(core.TECH_COMPONENT_SHORT[k], p) for k, p, _ in core.technical_signal_components(a)]
            total = core.technical_signal_score(a)[0]
            text = core.format_score_breakdown(parts, total)
            shown = [int(x) for x in re.findall(r"(?<=\s)([+-]\d+)(?=[、 →])", text)]
            self.assertEqual(sum(shown), total, text)
            self.assertTrue(text.endswith(f"合計 {total}"))


if __name__ == "__main__":
    unittest.main()
