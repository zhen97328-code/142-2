"""Tests for official institutional-data parsing and fail-safe behavior."""
import unittest
from datetime import date
from unittest.mock import patch

import institutional


class InstitutionalParserTests(unittest.TestCase):
    def test_twse_parser_maps_official_columns_and_checks_total(self):
        fields = [
            "證券代號", "外陸資買賣超股數(不含外資自營商)",
            "投信買賣超股數", "自營商買賣超股數", "三大法人買賣超股數",
        ]
        payload = {"fields": fields, "data": [["2330", "1000", "-200", "300", "1100"]]}
        parsed_date, records = institutional._parse_twse_payload(payload, date(2026, 12, 11))
        self.assertEqual(parsed_date, date(2026, 12, 11))
        self.assertEqual(records["2330"]["foreign_net"], 1000)
        self.assertEqual(records["2330"]["trust_net"], -200)
        self.assertEqual(records["2330"]["dealer_net"], 300)
        self.assertEqual(records["2330"]["total_net"], 1100)

    def test_twse_rejects_inconsistent_total(self):
        fields = [
            "證券代號", "外陸資買賣超股數(不含外資自營商)",
            "投信買賣超股數", "自營商買賣超股數", "三大法人買賣超股數",
        ]
        payload = {"fields": fields, "data": [["2330", "1000", "-200", "300", "9999"]]}
        _, records = institutional._parse_twse_payload(payload, date(2026, 12, 11))
        self.assertEqual(records, {})

    def test_tpex_parser_handles_roc_date_and_spaced_field_names(self):
        row = {
            "SecuritiesCompanyCode": "6488",
            "Date": "1151211",
            "Foreign Investors include Mainland Area Investors (Foreign Dealers excluded)-Difference": "1,000",
            "SecuritiesInvestmentTrustCompanies-Difference": "-200",
            "Dealers-Difference": "300",
            "TotalDifference": "1,100",
        }
        parsed = institutional._parse_tpex_row(row)
        self.assertEqual(parsed[0], "6488")
        self.assertEqual(parsed[1], date(2026, 12, 11))
        self.assertEqual(parsed[2]["total_net"], 1100)

    def test_tpex_rejects_missing_values_instead_of_fabricating_zero(self):
        row = {
            "SecuritiesCompanyCode": "6488",
            "Date": "1151211",
            "SecuritiesInvestmentTrustCompanies-Difference": "0",
            "Dealers-Difference": "0",
            "TotalDifference": "0",
        }
        self.assertIsNone(institutional._parse_tpex_row(row))

    def test_fetch_snapshot_keeps_unavailable_distinct_from_zero(self):
        twse = {"date": date(2026, 12, 11), "records": {}, "error": "network error"}
        tpex = {"date": date(2026, 12, 11), "records": {}, "error": "network error"}
        with patch.object(institutional, "_load_market_data", return_value=(twse, tpex)):
            result = institutional.fetch_institutional_snapshot("2330")
        self.assertEqual(result["status"], "資料不足")
        self.assertNotIn("total_net", result)

    def test_fetch_snapshot_returns_verified_zero_as_zero(self):
        snapshot = {
            "date": date(2026, 12, 11),
            "records": {"2330": {
                "foreign_net": 0, "trust_net": 0, "dealer_net": 0, "total_net": 0
            }},
            "error": None,
        }
        empty = {"date": None, "records": {}, "error": None}
        with patch.object(institutional, "_load_market_data", return_value=(snapshot, empty)):
            result = institutional.fetch_institutional_snapshot("2330")
        self.assertEqual(result["status"], "合格")
        self.assertEqual(result["total_net"], 0)
        self.assertEqual(result["unit"], "股")


if __name__ == "__main__":
    unittest.main()
