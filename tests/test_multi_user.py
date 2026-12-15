"""每個人有自己的最愛與設定：身分只來自網址金鑰，資料彼此隔離，雲端檔名不洩漏金鑰。"""
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import core
import remote_store
from tests.test_remote_state import SECRETS, FakeGitHub

TOKEN_A = "A" * 22
TOKEN_B = "B" * 22
UID_A = core.user_id_from_token(TOKEN_A)
UID_B = core.user_id_from_token(TOKEN_B)


class IdentityTests(unittest.TestCase):
    def test_valid_token_gives_stable_hash_that_hides_the_token(self):
        uid = core.user_id_from_token(TOKEN_A)
        self.assertEqual(uid, core.user_id_from_token(TOKEN_A))
        self.assertEqual(len(uid), 32)
        self.assertNotIn(TOKEN_A, uid)
        self.assertNotEqual(uid, core.user_id_from_token(TOKEN_B))

    def test_malformed_tokens_are_rejected_not_repaired(self):
        for bad in (None, "", "short", "a" * 15, "a" * 65, "../../etc/passwd" + "x" * 10, "a b" * 10,
                    "中文金鑰" * 8, ["a" * 20], 123):
            self.assertIsNone(core.user_id_from_token(bad), bad)

    def test_new_tokens_are_valid_and_unique(self):
        tokens = {core.new_user_token() for _ in range(200)}
        self.assertEqual(len(tokens), 200)
        self.assertTrue(all(core.user_id_from_token(t) for t in tokens))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fake = FakeGitHub()
        self.secrets = dict(SECRETS)
        for p in (
            patch.object(core, "DATA_DIR", self.tmp),
            patch.object(remote_store, "_request", self.fake),
            patch.object(remote_store.time, "sleep", lambda s: None),
            patch.object(core, "get_secret", side_effect=lambda n, d="": self.secrets.get(n, d)),
            patch.object(core, "REMOTE_RETRY_SECONDS", 0),
        ):
            p.start()
            self.addCleanup(p.stop)
        core._REMOTE.update(state="unknown", error="", last_attempt=0.0, last_payload=None, config_error=False)
        core._USERS_REMOTE.clear()
        self.addCleanup(core.set_user, None)

    def as_user(self, uid):
        core.set_user(uid)

    def wipe_local(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp)
        core._REMOTE.update(state="unknown", error="", last_attempt=0.0, last_payload=None)
        core._USERS_REMOTE.clear()

    def stored(self, path):
        text = self.fake.branches.get("app-data", {}).get(path)
        return json.loads(text) if text else None


class IsolationTests(Base):
    def test_favourites_and_settings_are_separate_per_user(self):
        self.as_user(UID_A)
        core.add_favorite("2330", "台積電")
        core.save_settings({"top_n": 100, "capital": 5_000_000})
        self.as_user(UID_B)
        state = core.load_state()
        self.assertEqual(state["watchlist"], [])
        self.assertEqual(state["settings"]["top_n"], core.DEFAULT_SETTINGS["top_n"])
        core.add_favorite("2317", "鴻海")
        self.as_user(UID_A)
        self.assertEqual([w["code"] for w in core.load_state()["watchlist"]], ["2330"])
        self.assertEqual(core.load_state()["settings"]["top_n"], 100)
        self.as_user(UID_B)
        self.assertEqual([w["code"] for w in core.load_state()["watchlist"]], ["2317"])

    def test_removing_a_favourite_only_affects_that_user(self):
        for uid in (UID_A, UID_B):
            self.as_user(uid)
            core.add_favorite("2330", "台積電")
        self.as_user(UID_A)
        core.remove_favorites(["2330"])
        self.assertEqual(core.load_state()["watchlist"], [])
        self.as_user(UID_B)
        self.assertEqual(len(core.load_state()["watchlist"]), 1)

    def test_personal_files_live_under_users_and_never_touch_the_shared_config(self):
        self.as_user(UID_A)
        core.add_favorite("2330", "台積電")
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "users", f"{UID_A}.json")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "config.json")))

    def test_threads_do_not_see_each_others_user(self):
        seen, barrier = {}, threading.Barrier(2)

        def run(name, uid):
            core.set_user(uid)
            barrier.wait()
            core.add_favorite("2330" if name == "a" else "2317", name)
            barrier.wait()
            seen[name] = [w["code"] for w in core.load_state()["watchlist"]]

        threads = [threading.Thread(target=run, args=("a", UID_A)), threading.Thread(target=run, args=("b", UID_B))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(seen, {"a": ["2330"], "b": ["2317"]})

    def test_legacy_single_file_is_not_given_to_a_personal_space(self):
        with open(os.path.join(self.tmp, "app_state.json"), "w", encoding="utf-8") as f:
            json.dump({"watchlist": [{"code": "2330", "name": "舊"}], "settings": {"top_n": 10}}, f)
        self.as_user(UID_A)
        self.assertEqual(core.load_state()["watchlist"], [])

    def test_user_scope_restores_the_previous_user(self):
        self.as_user(UID_A)
        with core.user_scope(UID_B):
            self.assertEqual(core.current_user(), UID_B)
        self.assertEqual(core.current_user(), UID_A)


class CloudTests(Base):
    def test_each_user_has_their_own_cloud_file_named_by_the_hash(self):
        self.as_user(UID_A)
        core.add_favorite("2330", "台積電")
        self.as_user(UID_B)
        core.add_favorite("2317", "鴻海")
        files = self.fake.branches["app-data"]
        self.assertEqual({p for p in files}, {f"users/{UID_A}.json", f"users/{UID_B}.json"})
        for path, text in files.items():
            self.assertNotIn(TOKEN_A, path + text)
            self.assertNotIn(TOKEN_B, path + text)
        self.assertEqual([w["code"] for w in self.stored(f"users/{UID_A}.json")["watchlist"]], ["2330"])
        self.assertEqual([w["code"] for w in self.stored(f"users/{UID_B}.json")["watchlist"]], ["2317"])

    def test_restart_restores_only_that_users_data(self):
        self.as_user(UID_A)
        core.add_favorite("2330", "台積電")
        self.as_user(UID_B)
        core.add_favorite("2317", "鴻海")
        self.wipe_local()
        self.as_user(UID_B)
        self.assertEqual([w["code"] for w in core.load_state()["watchlist"]], ["2317"])
        self.as_user(UID_A)
        self.assertEqual([w["code"] for w in core.load_state()["watchlist"]], ["2330"])

    def test_a_cloud_failure_for_one_user_is_not_shown_to_another(self):
        self.as_user(UID_A)
        self.fake.fail_next = [500] * 6      # 還原讀取 3 次 + 同步前確認 3 次，全部失敗
        core.add_favorite("2330", "台積電")
        self.assertEqual(core.sync_status()["state"], "error")
        self.as_user(UID_B)
        self.assertNotEqual(core.sync_status()["state"], "error")

    def test_cloud_read_failure_never_overwrites_a_users_cloud_file(self):
        self.as_user(UID_A)
        core.add_favorite("2330", "台積電")
        before = self.fake.branches["app-data"][f"users/{UID_A}.json"]
        self.wipe_local()
        self.as_user(UID_A)
        self.fake.fail_next = [500, 500, 500]
        core.load_state()                      # 還原失敗：不能把空白資料推上去
        self.assertEqual(self.fake.branches["app-data"][f"users/{UID_A}.json"], before)

    def test_shared_forward_log_path_is_not_per_user(self):
        import forward_test
        self.as_user(UID_A)
        self.assertEqual(forward_test._remote().path, forward_test.LOG_NAME)

    def test_scheduler_without_a_user_still_uses_the_shared_config(self):
        core.add_favorite("2330", "共用")
        self.assertEqual(self.stored("config.json")["watchlist"][0]["code"], "2330")


class ImportSharedTests(Base):
    def test_import_copies_old_shared_favourites_without_changing_them(self):
        core.add_favorite("2330", "台積電")      # 多人化之前的共用資料
        core.add_favorite("2317", "鴻海")
        self.as_user(UID_A)
        core.add_favorite("2330", "台積電")       # 已經有的不重複
        self.assertEqual(core.import_shared_watchlist(), 1)
        self.assertEqual(sorted(w["code"] for w in core.load_state()["watchlist"]), ["2317", "2330"])
        self.as_user(UID_B)
        self.assertEqual(core.load_state()["watchlist"], [])
        self.assertEqual(self.stored("config.json")["watchlist"][0]["code"], "2330")
        self.assertEqual(len(self.stored("config.json")["watchlist"]), 2)

    def test_import_with_no_shared_data_adds_nothing(self):
        self.as_user(UID_A)
        self.assertEqual(core.import_shared_watchlist(), 0)


class StandardScanTests(unittest.TestCase):
    FILTERS = {"market": "全部", "min_price": 0.0, "max_price": 0.0, "min_avg_lots": 0}

    def test_standard_setup_is_accepted(self):
        self.assertTrue(core.is_standard_scan("成交值前N名", 50, 4, 2.0, self.FILTERS))

    def test_any_deviation_is_rejected(self):
        cases = [("最愛 + 成交值前N名", 50, 4, 2.0, self.FILTERS), ("我的最愛", 50, 4, 2.0, self.FILTERS),
                 ("成交值前N名", 100, 4, 2.0, self.FILTERS), ("成交值前N名", 50, 5, 2.0, self.FILTERS),
                 ("成交值前N名", 50, 4, 3.0, self.FILTERS),
                 ("成交值前N名", 50, 4, 2.0, {**self.FILTERS, "market": "上市"}),
                 ("成交值前N名", 50, 4, 2.0, {**self.FILTERS, "min_price": 10.0}),
                 ("成交值前N名", 50, 4, 2.0, {**self.FILTERS, "min_avg_lots": 100})]
        for case in cases:
            self.assertFalse(core.is_standard_scan(*case), case)


if __name__ == "__main__":
    unittest.main()
