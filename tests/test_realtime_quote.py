import unittest
from datetime import datetime

import realtime_quote as rq

NOW = datetime(2026, 12, 16, 10, 42, 5, tzinfo=rq.TZ)

# 取自 Actions 探測的真實欄位（2026-12-16 盤中，z 為 "-"、成交價在 trade.z）
RAW_2330 = {
    "c": "2330", "n": "台積電", "ex": "tse", "d": "20261216", "t": "10:40:00",
    "z": "-", "y": "2000.0000", "o": "1980.0000", "h": "2000.0000", "l": "1960.0000",
    "u": "2200.0000", "w": "1800.0000", "v": "15621",
    "trade": {"t": "10:39:20", "v": 2, "z": "1985.0000", "ft": 20},
}


def payload(*rows, rtcode="0000"):
    return {"rtcode": rtcode, "rtmessage": "OK", "msgArray": list(rows)}


class FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def json(self):
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


class FakeHttp:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item


class ParseTests(unittest.TestCase):
    def test_dash_price_falls_back_to_last_trade_not_previous_close(self):
        q = rq.parse_quote(payload(RAW_2330), "2330", NOW)
        self.assertEqual(q["status"], "合格")
        self.assertEqual(q["price"], 1985.0)
        self.assertEqual(q["price_kind"], "最近一筆成交價")
        self.assertEqual(q["quote_time"].strftime("%H:%M:%S"), "10:39:20")
        self.assertAlmostEqual(q["change_pct"], -0.75)
        self.assertEqual(q["lag_seconds"], 165)

    def test_plain_traded_price_is_used_first(self):
        row = {**RAW_2330, "z": "1990.0000"}
        q = rq.parse_quote(payload(row), "2330", NOW)
        self.assertEqual((q["price"], q["price_kind"]), (1990.0, "成交價"))
        self.assertEqual(q["quote_time"].strftime("%H:%M:%S"), "10:40:00")

    def test_no_trade_at_all_is_reported_not_filled_with_previous_close(self):
        row = {**RAW_2330, "trade": None}
        q = rq.parse_quote(payload(row), "2330", NOW)
        self.assertEqual(q["status"], "無成交")
        self.assertIsNone(q["price"])
        self.assertEqual(q["prev_close"], 2000.0)

    def test_zero_or_garbage_prices_are_not_prices(self):
        for bad in ("0", "0.0000", "abc", "", None, "nan"):
            row = {**RAW_2330, "z": bad, "trade": {"z": bad, "t": "10:39:20"}}
            self.assertEqual(rq.parse_quote(payload(row), "2330", NOW)["status"], "無成交", bad)

    def test_price_outside_limit_range_is_rejected(self):
        row = {**RAW_2330, "z": "2500.0000"}
        q = rq.parse_quote(payload(row), "2330", NOW)
        self.assertEqual(q["status"], "失敗")
        self.assertIn("漲跌停", q["warnings"][0])

    def test_unknown_code_row_is_not_found(self):
        q = rq.parse_quote(payload({"ch": "tse_9999.tw"}), "9999", NOW)
        self.assertEqual(q["status"], "失敗")
        self.assertIn("查無", q["warnings"][0])

    def test_only_the_requested_code_is_used(self):
        other = {**RAW_2330, "c": "2059", "z": "5000.0000"}
        q = rq.parse_quote(payload(other, RAW_2330), "2330", NOW)
        self.assertEqual(q["code"], "2330")

    def test_bad_payloads_fail_cleanly(self):
        for bad in (None, [], "x", {"rtcode": "9999", "rtmessage": "boom", "msgArray": []}, {}):
            self.assertEqual(rq.parse_quote(bad, "2330", NOW)["status"], "失敗", bad)

    def test_old_date_is_flagged_as_not_today(self):
        row = {**RAW_2330, "d": "20261215", "z": "1990.0000"}
        q = rq.parse_quote(payload(row), "2330", NOW)
        self.assertFalse(q["is_today"])
        self.assertTrue(any("不是今天" in w for w in q["warnings"]))


class FetchTests(unittest.TestCase):
    def setUp(self):
        rq.reset_cooldown()
        self.addCleanup(rq.reset_cooldown)

    def test_success_asks_for_both_markets_in_one_call(self):
        http = FakeHttp(FakeResponse(payload(RAW_2330)))
        q = rq.fetch_quote("2330", session=http, now=NOW)
        self.assertEqual(q["status"], "合格")
        self.assertEqual(len(http.calls), 1)
        self.assertEqual(http.calls[0][1]["params"]["ex_ch"], "tse_2330.tw|otc_2330.tw")

    def test_suffix_is_stripped_and_bad_codes_never_reach_the_network(self):
        http = FakeHttp(FakeResponse(payload(RAW_2330)))
        self.assertEqual(rq.fetch_quote("2330.TW", session=http, now=NOW)["status"], "合格")
        for bad in ("", "2330|tse_1101.tw", "../x", "12", "A" * 9, None):
            self.assertEqual(rq.fetch_quote(bad, session=http, now=NOW)["status"], "失敗", bad)
        self.assertEqual(len(http.calls), 1)

    def test_retry_then_success(self):
        http = FakeHttp(RuntimeError("timeout"), FakeResponse(payload(RAW_2330)))
        self.assertEqual(rq.fetch_quote("2330", session=http, now=NOW)["status"], "合格")
        self.assertEqual(len(http.calls), 2)

    def test_failure_never_raises_and_starts_a_cooldown(self):
        clock = [1000.0]
        http = FakeHttp(RuntimeError("down"))
        q = rq.fetch_quote("2330", session=http, now=NOW, now_fn=lambda: clock[0])
        self.assertEqual(q["status"], "失敗")
        self.assertEqual(len(http.calls), rq.ATTEMPTS)
        # 冷卻期間：不再連網（避免我的最愛每一檔都等逾時）
        clock[0] += 10
        again = rq.fetch_quote("2317", session=http, now=NOW, now_fn=lambda: clock[0])
        self.assertEqual(again["status"], "失敗")
        self.assertEqual(len(http.calls), rq.ATTEMPTS)
        # 冷卻結束後恢復嘗試
        clock[0] += rq.COOLDOWN_SECONDS
        good = FakeHttp(FakeResponse(payload(RAW_2330)))
        self.assertEqual(rq.fetch_quote("2330", session=good, now=NOW, now_fn=lambda: clock[0])["status"], "合格")

    def test_http_error_and_bad_json_are_failures(self):
        for response in (FakeResponse({}, status=503), FakeResponse(ValueError("not json"))):
            rq.reset_cooldown()
            self.assertEqual(rq.fetch_quote("2330", session=FakeHttp(response), now=NOW)["status"], "失敗")

    def test_unknown_code_is_not_a_service_failure(self):
        http = FakeHttp(FakeResponse(payload({"ch": "x"})))
        q = rq.fetch_quote("9999", session=http, now=NOW)
        self.assertIn("查無", q["warnings"][0])
        self.assertEqual(len(http.calls), 1)  # 不重試
        good = FakeHttp(FakeResponse(payload(RAW_2330)))
        self.assertEqual(rq.fetch_quote("2330", session=good, now=NOW)["status"], "合格")  # 沒有觸發冷卻


class BatchTests(unittest.TestCase):
    def setUp(self):
        rq.reset_cooldown()
        self.addCleanup(rq.reset_cooldown)

    def test_many_codes_go_in_one_request(self):
        other = {**RAW_2330, "c": "2317", "n": "鴻海"}
        http = FakeHttp(FakeResponse(payload(RAW_2330, other)))
        got = rq.fetch_quotes(["2330", "2317"], session=http, now=NOW)
        self.assertEqual(len(http.calls), 1)
        self.assertEqual({c: q["status"] for c, q in got.items()}, {"2330": "合格", "2317": "合格"})
        self.assertEqual(got["2317"]["name"], "鴻海")

    def test_long_lists_are_split_into_batches(self):
        codes = [str(1000 + i) for i in range(rq.BATCH_SIZE * 2 + 1)]
        http = FakeHttp(FakeResponse(payload()))
        got = rq.fetch_quotes(codes, session=http, now=NOW)
        self.assertEqual(len(http.calls), 3)
        self.assertEqual(len(got), len(codes))
        self.assertTrue(all(q["status"] == "失敗" for q in got.values()))  # 查無不算服務故障

    def test_missing_and_malformed_codes_do_not_spoil_the_rest(self):
        http = FakeHttp(FakeResponse(payload(RAW_2330)))
        got = rq.fetch_quotes(["2330", "9999", "bad|x"], session=http, now=NOW)
        self.assertEqual(got["2330"]["status"], "合格")
        self.assertIn("查無", got["9999"]["warnings"][0])
        self.assertEqual(got["bad|x"]["status"], "失敗")
        self.assertNotIn("bad", http.calls[0][1]["params"]["ex_ch"])

    def test_outage_stops_after_the_first_batch(self):
        codes = [str(1000 + i) for i in range(rq.BATCH_SIZE * 3)]
        http = FakeHttp(RuntimeError("down"))
        got = rq.fetch_quotes(codes, session=http, now=NOW, now_fn=lambda: 1000.0)
        self.assertEqual(len(http.calls), rq.ATTEMPTS)  # 冷卻中，後面的批次不再等逾時
        self.assertTrue(all(q["status"] == "失敗" for q in got.values()))


if __name__ == "__main__":
    unittest.main()
