"""Push notifications must be self-describing and must never silently drop signals."""
import unittest
from datetime import datetime
from unittest.mock import patch

import core

TODAY = datetime.now(core.TZ).strftime("%Y-%m-%d")


def row(code="2330", **overrides):
    base = {
        "code": code, "name": f"股票{code}", "date": TODAY, "close": 100.0, "chg": 1.5,
        "score": 6, "reasons": "多頭排列、量增收紅(1.5倍)", "breakout": 105.0, "stop": 96.0,
        "institutional_status": "合格", "data_warnings": "",
    }
    base.update(overrides)
    return base


def render(rows):
    with patch.object(core, "load_state", return_value={"watchlist": []}):
        return core.format_signals(rows, "測試")


class FormatSignalsTests(unittest.TestCase):
    def test_message_states_data_date_and_institutional_inclusion(self):
        text = render([row()])
        self.assertIn(f"資料日 {TODAY}", text)
        self.assertNotIn("非當日", text)
        self.assertIn("法人已納入", text)

    def test_stale_date_and_excluded_institutional_data_are_flagged(self):
        text = render([row(date="2026-01-02", institutional_status="日期不符")])
        self.assertIn("2026-01-02（非當日）", text)
        self.assertIn("法人未納入（日期不符）", text)

    def test_data_quality_warning_is_shown(self):
        text = render([row(data_warnings="2 筆紀錄成交量為零")])
        self.assertIn("資料品質提醒：2 筆紀錄成交量為零", text)

    def test_missing_optional_fields_do_not_crash(self):
        minimal = {k: v for k, v in row().items()
                   if k not in ("institutional_status", "data_warnings", "date")}
        text = render([minimal])
        self.assertIn("法人未納入（資料不足）", text)


class SplitMessageTests(unittest.TestCase):
    def test_short_message_is_untouched(self):
        self.assertEqual(core.split_message("abc", 100), ["abc"])

    def test_every_signal_survives_and_chunks_respect_limit(self):
        text = render([row(code=str(1000 + i), reasons="理由" * 20) for i in range(10)])
        limit = 400
        chunks = core.split_message(text, limit)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= limit for c in chunks))
        joined = "\n".join(chunks)
        for i in range(10):
            self.assertIn(f"({1000 + i})", joined)
        self.assertIn("非投資建議", joined)  # footer lines are never dropped

    def test_a_stock_block_is_not_split_across_chunks(self):
        text = render([row(code=str(2000 + i)) for i in range(8)])
        for chunk in core.split_message(text, 420):
            for code in {f"({2000 + i})" for i in range(8)}:
                if code in chunk:
                    # the headline line and its continuation lines stay together
                    start = chunk.index(code)
                    self.assertIn("突破參考", chunk[start:].split("\n股票")[0])

    def test_oversized_single_block_is_hard_split_without_loss(self):
        chunks = core.split_message("x" * 250, 100)
        self.assertEqual("".join(chunks), "x" * 250)
        self.assertTrue(all(len(c) <= 100 for c in chunks))


class PushMessageTests(unittest.TestCase):
    CFG = {"discord": "https://example.invalid/hook"}

    def test_long_message_is_sent_in_several_parts_to_discord(self):
        text = render([row(code=str(3000 + i), reasons="理由" * 80) for i in range(10)])
        self.assertGreater(len(text), core.DISCORD_LIMIT)  # precondition: must need splitting
        sent = []
        with patch.object(core, "send_discord", side_effect=lambda w, t: sent.append(t) or "Discord ✅"):
            result = core.push_message(text, self.CFG)
        self.assertGreater(len(sent), 1)
        self.assertTrue(all(len(t) <= core.DISCORD_LIMIT for t in sent))
        for i in range(10):
            self.assertIn(f"({3000 + i})", "\n".join(sent))
        self.assertIn("✅", result[0])

    def test_any_failed_part_is_reported_as_failure(self):
        text = render([row(code=str(4000 + i), reasons="理由" * 80) for i in range(10)])
        self.assertGreater(len(text), core.DISCORD_LIMIT)  # precondition: must need splitting
        outcomes = iter(["Discord ✅", "Discord ❌ 500 boom"] + ["Discord ✅"] * 20)
        with patch.object(core, "send_discord", side_effect=lambda w, t: next(outcomes)):
            result = core.push_message(text, self.CFG)
        self.assertNotIn("✅", result[0])  # so push_signals will retry instead of marking sent
        self.assertIn("失敗", result[0])

    def test_no_channel_configured_is_reported(self):
        self.assertEqual(core.push_message("hi", {}), ["⚠️ 尚未設定任何推播管道"])


if __name__ == "__main__":
    unittest.main()
