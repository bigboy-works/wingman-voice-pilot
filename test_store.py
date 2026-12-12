"""Persistence store, invite isolation, and profile files."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("WINGMAN_DATA_DIR")
        os.environ["WINGMAN_DATA_DIR"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("WINGMAN_DATA_DIR", None)
        else:
            os.environ["WINGMAN_DATA_DIR"] = self._old
        self._tmp.cleanup()

    def test_profile_files_stay_in_the_configured_data_dir(self) -> None:
        from persistence import load_baseline, save_baseline, set_profile_context
        from profiles import create_profile, list_profiles

        created = create_profile("Alex")
        set_profile_context(created["id"])
        save_baseline({"rate": 140.0, "pitch": 180.0, "volume": 0.1, "sample_count": 2})
        loaded = load_baseline()
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["rate"], 140.0)
        names = [row["name"] for row in list_profiles()]
        self.assertEqual(names, ["Alex"])
        self.assertTrue((Path(self._tmp.name) / "profiles" / created["id"] / "baseline.json").exists())

    def test_invite_binds_one_profile_and_hides_the_code(self) -> None:
        from access import bind_invite, create_invite, find_invite, list_invites
        from profiles import create_profile

        code = create_invite("Alex")
        self.assertIsNone(find_invite("not-a-code"))
        found = find_invite(code)
        self.assertIsNotNone(found)
        self.assertIsNone(found.get("profile_id"))
        first = create_profile("Alex")
        bound = bind_invite(code, first["id"])
        self.assertEqual(bound["profile_id"], first["id"])
        second = create_profile("Sam")
        again = bind_invite(code, second["id"])
        self.assertEqual(again["profile_id"], first["id"])
        listed = list_invites()
        self.assertEqual(listed[0]["status"], "in use")
        self.assertNotIn(code, str(listed))
        stored = (Path(self._tmp.name) / "access" / "invites.json").read_text(encoding="utf-8")
        self.assertNotIn(code, stored)

    def test_login_opens_only_the_matching_account(self) -> None:
        from accounts import authenticate, create_account, validate_new_account
        from profiles import create_profile

        alex = create_profile("Alex Rivera")
        validate_new_account("Alex", "Rivera", "Alex.Rivera@example.com", "bluebird")
        create_account("Alex", "Rivera", "Alex.Rivera@example.com", "bluebird", alex["id"])
        matched = authenticate("alex.rivera@example.com", "bluebird")
        self.assertIsNotNone(matched)
        self.assertEqual(matched["profile_id"], alex["id"])
        self.assertEqual(matched["name"], "Alex Rivera")
        self.assertIsNone(authenticate("alex.rivera@example.com", "wrong-password"))
        self.assertIsNone(authenticate("sam.rivera@example.com", "bluebird"))
        self.assertIsNone(authenticate("Alex Rivera", "bluebird"))
        stored = (Path(self._tmp.name) / "access" / "accounts.json").read_text(encoding="utf-8")
        self.assertNotIn("bluebird", stored)
        with self.assertRaises(ValueError):
            validate_new_account("Alex", "Rivera", "alex.rivera@example.com", "another-password")
        with self.assertRaises(ValueError):
            validate_new_account("Alex", "", "other@example.com", "bluebird")

    def test_email_invite_reuses_the_same_profile(self) -> None:
        from accounts import create_login_link, profile_id_for_email, redeem_login_link
        from profiles import create_profile

        first = create_profile("alex@example.com")
        token = create_login_link("alex@example.com", first["id"], email="Alex@example.com")
        self.assertEqual(profile_id_for_email("alex@example.com"), first["id"])
        opened = redeem_login_link(token)
        self.assertIsNotNone(opened)
        self.assertEqual(opened["profile_id"], first["id"])
        self.assertEqual(opened["email"], "alex@example.com")
        later = create_login_link("alex@example.com", profile_id_for_email("alex@example.com"), email="alex@example.com")
        again = redeem_login_link(later)
        self.assertEqual(again["profile_id"], first["id"])

    def test_magic_link_email_includes_the_sign_in_url(self) -> None:
        from unittest.mock import patch
        from mailer import send_magic_link

        captured = {}

        class FakeResponse:
            def read(self) -> bytes:
                return b'{"id":"email_123"}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(request, timeout=15):
            captured["url"] = request.full_url
            captured["body"] = json_body(request.data)
            captured["auth"] = request.get_header("Authorization")
            return FakeResponse()

        def json_body(raw: bytes) -> dict:
            import json
            return json.loads(raw.decode("utf-8"))

        old = os.environ.get("RESEND_API_KEY")
        os.environ["RESEND_API_KEY"] = "re_test_key"
        try:
            with patch("mailer.urllib.request.urlopen", fake_urlopen):
                sent = send_magic_link("alex@example.com", "https://example.test/?login=abc")
        finally:
            if old is None:
                os.environ.pop("RESEND_API_KEY", None)
            else:
                os.environ["RESEND_API_KEY"] = old
        self.assertEqual(sent["id"], "email_123")
        self.assertEqual(captured["url"], "https://api.resend.com/emails")
        self.assertEqual(captured["body"]["to"], ["alex@example.com"])
        self.assertIn("https://example.test/?login=abc", captured["body"]["text"])
        self.assertIn("https://example.test/?login=abc", captured["body"]["html"])
        self.assertEqual(captured["auth"], "Bearer re_test_key")

    def test_personal_login_link_opens_the_named_profile(self) -> None:
        from accounts import create_login_link, list_login_links, profile_id_for_name, redeem_login_link
        from profiles import create_profile

        alex = create_profile("Alex")
        token = create_login_link("Alex", alex["id"])
        self.assertIsNone(redeem_login_link("not-a-link"))
        opened = redeem_login_link(token)
        self.assertIsNotNone(opened)
        self.assertEqual(opened["profile_id"], alex["id"])
        self.assertEqual(opened["name"], "Alex")
        again = redeem_login_link(token)
        self.assertEqual(again["profile_id"], alex["id"])
        self.assertEqual(profile_id_for_name("alex"), alex["id"])
        listed = list_login_links()
        self.assertEqual(listed[0]["status"], "opened")
        self.assertNotIn(token, str(listed))
        stored = (Path(self._tmp.name) / "access" / "login_links.json").read_text(encoding="utf-8")
        self.assertNotIn(token, stored)

    def test_delete_profile_removes_its_files_account_and_links(self) -> None:
        from accounts import (
            authenticate,
            create_account,
            create_login_link,
            list_accounts,
            list_login_links,
            redeem_login_link,
        )
        from persistence import save_baseline, set_profile_context
        from profiles import create_profile, delete_profile, get_profile, list_profiles, profile_dir

        alex = create_profile("Alex Rivera")
        sam = create_profile("Sam Lee")
        set_profile_context(alex["id"])
        save_baseline({"rate": 120.0})
        create_account("Alex", "Rivera", "alex.rivera@example.com", "bluebird", alex["id"])
        token = create_login_link("alex.rivera@example.com", alex["id"], email="alex.rivera@example.com")
        sam_token = create_login_link("sam.lee@example.com", sam["id"], email="sam.lee@example.com")
        delete_profile(alex["id"])
        self.assertIsNone(get_profile(alex["id"]))
        self.assertFalse(profile_dir(alex["id"]).exists())
        self.assertEqual([row["id"] for row in list_profiles()], [sam["id"]])
        self.assertIsNone(authenticate("alex.rivera@example.com", "bluebird"))
        self.assertIsNone(redeem_login_link(token))
        self.assertEqual(list_accounts(), [])
        self.assertEqual([row["profile_id"] for row in list_login_links()], [sam["id"]])
        opened = redeem_login_link(sam_token)
        self.assertIsNotNone(opened)
        self.assertEqual(opened["profile_id"], sam["id"])
        with self.assertRaises(ValueError):
            delete_profile("../outside")
        self.assertIsNotNone(get_profile(sam["id"]))

    def test_two_profiles_keep_separate_baselines(self) -> None:
        from persistence import load_baseline, save_baseline, set_profile_context
        from profiles import create_profile

        alex = create_profile("Alex")
        sam = create_profile("Sam")
        set_profile_context(alex["id"])
        save_baseline({"rate": 120.0})
        set_profile_context(sam["id"])
        save_baseline({"rate": 180.0})
        set_profile_context(alex["id"])
        self.assertEqual(load_baseline()["rate"], 120.0)
        set_profile_context(sam["id"])
        self.assertEqual(load_baseline()["rate"], 180.0)


if __name__ == "__main__":
    unittest.main()
