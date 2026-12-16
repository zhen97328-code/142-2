import unittest

import ui_style


class UiStyleTests(unittest.TestCase):
    def test_hero_escapes_all_dynamic_text(self):
        html = ui_style.hero("<b>標題</b>", "<script>x</script>", [("<img src=x>", "warn")])
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertNotIn("<b>", html)
        self.assertIn("&lt;img src=x&gt;", html)

    def test_unknown_tone_falls_back_to_plain_chip(self):
        self.assertIn('class="chip"', ui_style.chip("x", "nonsense"))
        self.assertIn('class="chip warn"', ui_style.chip("x", "warn"))

    def test_phone_grid_rule_is_scoped_to_the_kpi_containers_only(self):
        css = ui_style.CSS
        self.assertIn("@media (max-width: 640px)", css)
        media = css.split("@media (max-width: 640px)")[1].split("/* 標題橫幅 */")[0]
        self.assertIn('_kpi_', media)
        # 不能是全站規則，否則查詢表單、報價區的欄位也會被打散
        self.assertNotIn('\n  [data-testid="stHorizontalBlock"]', media)

    def test_verdict_tones(self):
        self.assertEqual(ui_style.verdict_tone("有證據支持"), "ok")
        self.assertEqual(ui_style.verdict_tone("較差"), "bad")
        self.assertEqual(ui_style.verdict_tone("證據不足"), "warn")
        self.assertEqual(ui_style.verdict_tone(None), "warn")  # 沒有資料時不顯示成「好」


if __name__ == "__main__":
    unittest.main()
