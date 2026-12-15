"""Cloud persistence of favourites/settings, against an in-memory fake of the GitHub API."""
import base64
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import requests

import core
import remote_store

SECRETS = {"STATE_GITHUB_TOKEN": "ghp_SECRET_TOKEN_VALUE", "STATE_GITHUB_REPO": "owner/repo"}


class Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body if body is not None else {}

    def json(self):
        return self._body


class FakeGitHub:
    """Just enough of the REST API: repo, ref, contents GET/PUT, trees, commits, refs."""

    def __init__(self):
        self.branches = {}      # branch -> {path: text}
        self.calls = []
        self.fail_next = []     # statuses (or exceptions) to return before behaving normally
        self.conflict_puts = 0  # number of PUTs to answer 409
        self.tokens_seen = set()

    @staticmethod
    def sha(text):
        return hashlib.sha1(text.encode()).hexdigest()

    def __call__(self, method, url, token, **kw):
        self.tokens_seen.add(token)
        endpoint = url.split("/repos/owner/repo", 1)[1].lstrip("/")
        self.calls.append((method, endpoint))
        if self.fail_next:
            item = self.fail_next.pop(0)
            if isinstance(item, Exception):
                raise item
            return Resp(item, {"message": "boom"})
        if endpoint == "":
            return Resp(200, {"full_name": "owner/repo"})
        if endpoint.startswith("git/ref/heads/"):
            return Resp(200 if endpoint.rsplit("/", 1)[1] in self.branches else 404)
        if endpoint == "git/trees":
            entry = kw["json"]["tree"][0]
            self._pending = {entry["path"]: entry["content"]}
            return Resp(201, {"sha": "tree1"})
        if endpoint == "git/commits":
            assert kw["json"]["parents"] == [], "data branch must start without code history"
            return Resp(201, {"sha": "commit1"})
        if endpoint == "git/refs":
            self.branches[kw["json"]["ref"].split("/", 2)[2]] = dict(self._pending)
            return Resp(201)
        if endpoint.startswith("contents/"):
            path = endpoint.split("/", 1)[1]
            if method == "GET":
                files = self.branches.get(kw["params"]["ref"], {})
                if path not in files:
                    return Resp(404, {"message": "Not Found"})
                text = files[path]
                return Resp(200, {"content": base64.encodebytes(text.encode()).decode(),
                                  "sha": self.sha(text)})
            body = kw["json"]
            files = self.branches[body["branch"]]
            if self.conflict_puts:
                self.conflict_puts -= 1
                return Resp(409, {"message": "conflict"})
            if path in files and body.get("sha") != self.sha(files[path]):
                return Resp(409, {"message": "sha mismatch"})
            files[path] = base64.b64decode(body["content"]).decode()
            return Resp(200)
        raise AssertionError(f"unexpected call {method} {endpoint}")

    def stored(self, branch="app-data"):
        text = self.branches.get(branch, {}).get("config.json")
        return json.loads(text) if text else None


class RemoteStateCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fake = FakeGitHub()
        patches = [
            patch.object(core, "DATA_DIR", self.tmp),
            patch.object(remote_store, "_request", self.fake),
            patch.object(remote_store.time, "sleep", lambda s: None),
            patch.object(core, "get_secret", side_effect=lambda n, d="": self.secrets.get(n, d)),
            patch.object(core, "REMOTE_RETRY_SECONDS", 0),
        ]
        self.secrets = dict(SECRETS)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.reset_memory()

    def reset_memory(self):
        core._REMOTE.update(state="unknown", error="", last_attempt=0.0, last_payload=None)

    def wipe_local(self):
        """What a Streamlit Cloud restart does: the local files and process memory are gone."""
        for name in os.listdir(self.tmp):
            os.remove(os.path.join(self.tmp, name))
        self.reset_memory()


class RoundTripTests(RemoteStateCase):
    def test_favourites_and_settings_survive_a_restart(self):
        core.add_favorite("2330", "台積電")
        core.add_favorite("2317", "鴻海")
        core.save_settings({"min_score": 4, "market": "上櫃", "min_price": 20.0})
        self.assertEqual(core.sync_status()["state"], "synced")
        self.wipe_local()
        state = core.load_state()
        self.assertEqual([w["code"] for w in state["watchlist"]], ["2330", "2317"])
        self.assertEqual(state["settings"]["min_score"], 4)
        self.assertEqual(state["settings"]["market"], "上櫃")
        self.assertEqual(state["settings"]["min_price"], 20.0)

    def test_removal_survives_a_restart(self):
        core.add_favorite("2330", "台積電")
        core.add_favorite("2317", "鴻海")
        core.remove_favorites(["2330"])
        self.wipe_local()
        self.assertEqual([w["code"] for w in core.load_state()["watchlist"]], ["2317"])

    def test_first_save_creates_an_orphan_data_branch(self):
        core.add_favorite("2330", "台積電")
        self.assertIn("app-data", self.fake.branches)
        self.assertEqual(self.fake.stored()["watchlist"][0]["code"], "2330")

    def test_unchanged_state_is_not_pushed_again(self):
        core.add_favorite("2330", "台積電")
        before = len(self.fake.calls)
        core.save_settings({})
        self.assertEqual(len(self.fake.calls), before)

    def test_telegram_chat_id_is_not_uploaded(self):
        core.save_settings({"tg_chat": "123456789", "min_score": 3})
        self.assertNotIn("tg_chat", self.fake.stored()["settings"])
        self.assertEqual(core.load_state()["settings"]["tg_chat"], "123456789")  # still kept locally

    def test_token_is_only_sent_as_credentials_never_stored_or_shown(self):
        core.add_favorite("2330", "台積電")
        self.assertNotIn("ghp_SECRET_TOKEN_VALUE", json.dumps(self.fake.branches))
        self.fake.fail_next = [401]
        core.save_settings({"min_score": 5})
        self.assertNotIn("ghp_SECRET_TOKEN_VALUE", json.dumps(core.sync_status()))


class SafetyTests(RemoteStateCase):
    def test_failed_restore_never_overwrites_the_cloud_copy(self):
        core.add_favorite("2330", "台積電")
        core.add_favorite("2317", "鴻海")
        self.wipe_local()
        self.fake.fail_next = [500] * 6                # both restore attempts (load, then the save's own load) fail
        state = core.load_state()
        self.assertEqual(state["watchlist"], [])
        self.assertEqual(core.sync_status()["state"], "error")
        # user keeps working on a blank local copy while the cloud is unreachable at load time
        core.add_favorite("2454", "聯發科")
        codes = {w["code"] for w in self.fake.stored()["watchlist"]}
        self.assertEqual(codes, {"2330", "2317", "2454"}, "cloud data must be merged, not replaced")
        self.assertEqual({w["code"] for w in core.load_state()["watchlist"]}, codes)

    def test_push_is_refused_while_the_cloud_cannot_be_read(self):
        core.add_favorite("2330", "台積電")
        self.wipe_local()
        self.fake.fail_next = [500] * 9                # three read attempts each: load, save's load, pre-push read
        core.load_state()
        core.add_favorite("2454", "聯發科")
        self.assertEqual([w["code"] for w in self.fake.stored()["watchlist"]], ["2330"])
        status = core.sync_status()
        self.assertEqual(status["state"], "error")
        self.assertIn("只存在本機", status["message"])

    def test_corrupt_cloud_file_is_not_treated_as_empty(self):
        self.fake.branches["app-data"] = {"config.json": "not json {"}
        core.load_state()
        self.assertEqual(core.sync_status()["state"], "error")
        core.add_favorite("2330", "台積電")
        self.assertEqual(self.fake.branches["app-data"]["config.json"], "not json {")

    def test_non_object_cloud_file_is_rejected(self):
        self.fake.branches["app-data"] = {"config.json": "[1, 2]"}
        core.load_state()
        self.assertEqual(core.sync_status()["state"], "error")

    def test_local_changes_to_settings_win_over_cloud_in_the_merge(self):
        core.save_settings({"min_score": 4, "top_n": 7})
        self.wipe_local()
        self.fake.fail_next = [500] * 6
        core.load_state()
        core.save_settings({"min_score": 6})
        stored = self.fake.stored()["settings"]
        self.assertEqual(stored["min_score"], 6)      # changed now
        self.assertEqual(stored["top_n"], 7)          # not clobbered by the local default

    def test_not_configured_means_local_only_and_says_so(self):
        self.secrets.clear()
        core.add_favorite("2330", "台積電")
        self.assertEqual(self.fake.calls, [])
        status = core.sync_status()
        self.assertFalse(status["enabled"])
        self.assertIn("可能遺失", status["message"])
        self.assertEqual(core.load_state()["watchlist"][0]["code"], "2330")

    def test_bad_repo_setting_is_reported_not_ignored(self):
        self.secrets["STATE_GITHUB_REPO"] = "not-a-valid-repo"
        core.add_favorite("2330", "台積電")
        self.assertEqual(core.sync_status()["state"], "error")
        self.assertIn("owner/name", core.sync_status()["error"])

    def test_local_data_is_kept_when_the_push_fails(self):
        core.add_favorite("2317", "鴻海")             # establishes a synced state
        self.fake.fail_next = [403]
        core.add_favorite("2330", "台積電")
        self.assertEqual([w["code"] for w in core.load_state()["watchlist"]], ["2317", "2330"])
        status = core.sync_status()
        self.assertEqual(status["state"], "error")
        self.assertIn("403", status["error"])

    def test_recovers_after_a_failed_push(self):
        core.add_favorite("2301", "光寶科")
        self.fake.fail_next = [403]
        core.add_favorite("2330", "台積電")
        self.assertEqual(core.sync_status()["state"], "error")
        core.add_favorite("2317", "鴻海")                 # next save succeeds and carries everything
        self.assertEqual(core.sync_status()["state"], "synced")
        self.assertEqual({w["code"] for w in self.fake.stored()["watchlist"]}, {"2301", "2330", "2317"})


class CrashProofTests(RemoteStateCase):
    """A broken cloud setup must show a warning, never take the website down."""

    def test_token_with_newline_or_fullwidth_characters_is_rejected_before_any_request(self):
        for bad in ("github_pat_abc\ndef", "github_pat_ａｂｃ", "github pat abc", "github_pat_\u201cabc"):
            self.secrets["STATE_GITHUB_TOKEN"] = bad
            self.reset_memory()
            core.add_favorite("2330", "台積電")          # must not raise
            status = core.sync_status()
            self.assertEqual(status["state"], "error", bad)
            self.assertIn("不合法的字元", status["error"])
            self.assertNotIn("ａｂｃ", json.dumps(status, ensure_ascii=False))
        self.assertEqual(self.fake.calls, [], "no request may be made with a malformed token")
        self.assertEqual(core.load_state()["watchlist"][0]["code"], "2330")

    def test_unexpected_exception_from_the_http_layer_is_contained(self):
        def explode(method, url, token, **kw):
            raise ValueError(f"Invalid header value b'Bearer {token}'")
        with patch.object(remote_store, "_request", explode):
            core.add_favorite("2330", "台積電")
            core.load_state()
        status = core.sync_status()
        self.assertEqual(status["state"], "error")
        self.assertNotIn("ghp_SECRET_TOKEN_VALUE", json.dumps(status, ensure_ascii=False))
        self.assertEqual(core.load_state()["watchlist"][0]["code"], "2330")

    def test_unexpected_exception_inside_sync_logic_is_contained(self):
        with patch.object(remote_store, "fetch", side_effect=RuntimeError("secret ghp_SECRET_TOKEN_VALUE")):
            core.add_favorite("2330", "台積電")
        status = core.sync_status()
        self.assertEqual(status["state"], "error")
        self.assertNotIn("ghp_SECRET_TOKEN_VALUE", json.dumps(status, ensure_ascii=False))

    def test_fixing_the_secret_clears_the_configuration_error(self):
        self.secrets["STATE_GITHUB_TOKEN"] = "bad token"
        core.add_favorite("2330", "台積電")
        self.assertEqual(core.sync_status()["state"], "error")
        self.secrets["STATE_GITHUB_TOKEN"] = "ghp_SECRET_TOKEN_VALUE"
        core.add_favorite("2317", "鴻海")
        self.assertEqual(core.sync_status()["state"], "synced")
        self.assertEqual({w["code"] for w in self.fake.stored()["watchlist"]}, {"2330", "2317"})

    def test_surrounding_whitespace_in_the_secret_is_tolerated(self):
        self.secrets["STATE_GITHUB_TOKEN"] = "  ghp_SECRET_TOKEN_VALUE \n"
        core.add_favorite("2330", "台積電")
        self.assertEqual(core.sync_status()["state"], "synced")
        self.assertEqual(self.fake.tokens_seen, {"ghp_SECRET_TOKEN_VALUE"})


class ProtocolTests(RemoteStateCase):
    def test_version_conflict_is_retried(self):
        core.add_favorite("2330", "台積電")
        self.fake.conflict_puts = 2
        core.add_favorite("2317", "鴻海")
        self.assertEqual(core.sync_status()["state"], "synced")
        self.assertEqual(len(self.fake.stored()["watchlist"]), 2)

    def test_endless_conflict_is_reported(self):
        core.add_favorite("2330", "台積電")
        self.fake.conflict_puts = 99
        core.add_favorite("2317", "鴻海")
        self.assertEqual(core.sync_status()["state"], "error")
        self.assertIn("衝突", core.sync_status()["error"])

    def test_transient_server_errors_are_retried(self):
        self.fake.fail_next = [502, requests.ConnectTimeout()]
        core.add_favorite("2330", "台積電")
        self.assertEqual(core.sync_status()["state"], "synced")
        self.assertEqual(self.fake.stored()["watchlist"][0]["code"], "2330")

    def test_auth_failure_is_not_retried_and_is_explained(self):
        cfg = remote_store.RemoteConfig(token="t", repo="owner/repo")
        self.fake.fail_next = [401]
        with self.assertRaises(remote_store.RemoteError) as caught:
            remote_store.fetch(cfg)
        self.assertEqual(len(self.fake.calls), 1, "401 must not be retried")
        self.assertIn("權杖", str(caught.exception))

    def test_missing_repo_access_is_reported(self):
        original = self.fake.__call__

        def no_repo(method, url, token, **kw):
            if url.endswith("/repos/owner/repo"):
                return Resp(404, {"message": "Not Found"})
            return original(method, url, token, **kw)

        with patch.object(remote_store, "_request", no_repo):
            core.load_state()
        self.assertEqual(core.sync_status()["state"], "error")
        self.assertIn("repo", core.sync_status()["error"])


if __name__ == "__main__":
    unittest.main()
