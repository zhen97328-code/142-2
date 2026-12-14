"""Scoring must not mix data from different dates or hide data-quality context."""
import unittest
from unittest.mock import patch

import pandas as pd

import core

QUALITY_OK = {
    "status": "合格", "age_days": 0, "age_trading_days": 0,
    "calendar_status": "證交所行事曆", "warnings": [],
}


def price_frame(rows=30):
    index = pd.bdate_range("2026-01-01", periods=rows)
    close = [100.0 + i * 0.2 for i in range(rows)]
    return pd.DataFrame({
        "Open": [c - 0.3 for c in close], "High": [c + 0.8 for c in close],
        "Low": [c - 0.8 for c in close], "Close": close,
        "Volume": [1_000_000] * rows,
    }, index=index)


def institutional(date, total_net=200_000):
    return {
        "status": "合格", "date": date, "market": "上市", "source": "TWSE T86",
        "foreign_net": total_net, "trust_net": 0, "dealer_net": 0, "total_net": total_net,
        "warnings": [],
    }


def score_with(inst):
    frame = price_frame()
    with patch.object(core, "fetch_tw_stock_df", return_value=(frame, "2330.TW")), \
         patch.object(core, "validate_price_history", return_value=dict(QUALITY_OK)), \
         patch.object(core.institutional, "fetch_institutional_snapshot", return_value=inst):
        return core.score_stock("2330", "台積電", 2.0), frame.index[-1].strftime("%Y-%m-%d")


class InstitutionalDateAlignmentTests(unittest.TestCase):
    def test_same_date_flow_is_scored(self):
        baseline, price_date = score_with({"status": "資料不足", "warnings": ["x"]})
        row, _ = score_with(institutional(price_date))
        self.assertEqual(row["institutional_status"], "合格")
        # 20 萬股 / 100 萬股均量 = 20%，超過 5% 門檻 → 2 分
        self.assertEqual(row["institutional_score"], 2)
        self.assertEqual(row["score"], baseline["score"] + 2)
        self.assertIn("三大法人", row["reasons"])

    def test_flow_from_another_date_is_not_scored_and_is_labelled(self):
        baseline, price_date = score_with({"status": "資料不足", "warnings": ["x"]})
        row, _ = score_with(institutional("2026-01-02"))
        self.assertNotEqual(price_date, "2026-01-02")
        self.assertEqual(row["institutional_status"], "日期不符")
        self.assertEqual(row["institutional_score"], 0)
        self.assertEqual(row["score"], baseline["score"])
        self.assertIn("不一致", row["reasons"])
        self.assertIn("2026-01-02", row["reasons"])
        # The mismatched date stays visible instead of being silently replaced.
        self.assertEqual(row["institutional_date"], "2026-01-02")

    def test_missing_institutional_data_is_not_zero_flow(self):
        row, _ = score_with({"status": "資料不足", "warnings": ["API down"]})
        self.assertEqual(row["institutional_status"], "資料不足")
        self.assertEqual(row["institutional_score"], 0)
        self.assertIn("未納入評分", row["reasons"])


if __name__ == "__main__":
    unittest.main()
