import unittest
from unittest.mock import patch

from sources.twitter.tweets import Tweets, _items, _next_cursor, timeline_credentials


class TimelineTests(unittest.TestCase):
    def test_legacy_personality_keeps_its_key(self):
        source = timeline_credentials({"api_key": "saved"}, {"BLIPBIRD_API_KEY": "new"})
        self.assertEqual(source, ("twitterapi.io", "saved"))

    def test_missing_key_does_not_borrow_another_provider_key(self):
        env = {"TWITTER_TIMELINE_PROVIDER": "blipbird", "TWITTERAPIIO_API_KEY": "old"}
        self.assertEqual(timeline_credentials({"api_key": "saved"}, env), ("blipbird", ""))
        with self.assertRaises(ValueError):
            timeline_credentials({}, {"TWITTER_TIMELINE_PROVIDER": "invalid"})

    def test_timeline_and_parent_hydration_use_same_key(self):
        env = {"TWITTER_TIMELINE_PROVIDER": "blipbird", "BLIPBIRD_API_KEY": "new"}
        provider, key = timeline_credentials({"api_key": "saved"}, env)
        tw = Tweets("alice", key, user_id="internal", provider=provider, min_interval=0)
        self.assertNotIn("X-User-Id", tw._session.headers)
        self.assertEqual(tw._session.headers["X-API-Key"], "new")
        with patch.object(tw._session, "get") as get:
            get.return_value.status_code = 200
            get.return_value.json.side_effect = [
                {"data": {"tweets": [{"id": "2"}]}, "next_cursor": "next"},
                {"tweets": [{"id": "1"}]},
            ]
            page = tw._fetch_timeline_page("cursor")
            self.assertEqual(_items(page), [{"id": "2"}])
            self.assertEqual(_next_cursor(page), "next")
            self.assertEqual(tw._hydrate_tweets(["1"], {}), [{"id": "1"}])
            self.assertEqual(get.call_args_list[0].args[0], "https://api.blipbird.com/twitter/user/last_tweets")
            self.assertEqual(get.call_args_list[0].kwargs["params"]["cursor"], "cursor")
            self.assertEqual(get.call_args.args[0], "https://api.blipbird.com/twitter/tweets")
            self.assertFalse(get.call_args.kwargs["allow_redirects"])

    def test_shutdown_and_error_envelopes_do_not_look_like_empty_pages(self):
        tw = Tweets("alice", "legacy", min_interval=0)
        with patch.object(tw._session, "get") as get:
            get.return_value.status_code = 410
            with self.assertRaisesRegex(RuntimeError, "410"):
                tw._fetch_timeline_page()
            get.assert_called_once()
            get.return_value.status_code = 200
            get.return_value.json.return_value = {"status": "error"}
            with self.assertRaises(RuntimeError):
                tw._fetch_timeline_page()
