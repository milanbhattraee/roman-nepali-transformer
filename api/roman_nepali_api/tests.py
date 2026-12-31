import json
from unittest.mock import Mock, patch

from django.test import SimpleTestCase, TestCase

from roman_nepali_api import views


class TranslateApiTests(SimpleTestCase):
    @patch("roman_nepali_api.views.get_predictor")
    def test_post_translates_text(self, get_predictor: Mock) -> None:
        predictor = Mock()
        predictor.translate.return_value = "के छ खबर"
        get_predictor.return_value = predictor

        response = self.client.post(
            "/api/translate/",
            data=json.dumps({"text": "k xa khabar"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"translation": "के छ खबर"})
        predictor.translate.assert_called_once_with("k xa khabar")

    @patch("roman_nepali_api.views.get_predictor")
    def test_accepts_exactly_100000_characters(
        self, get_predictor: Mock
    ) -> None:
        predictor = Mock()
        predictor.translate.return_value = "ok"
        get_predictor.return_value = predictor
        text = "k" * 100_000

        response = self.client.post(
            "/api/translate/",
            data=json.dumps({"text": text}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        predictor.translate.assert_called_once_with(text)

    @patch("roman_nepali_api.views.get_predictor")
    def test_rejects_text_over_100000_characters(
        self, get_predictor: Mock
    ) -> None:
        response = self.client.post(
            "/api/translate/",
            data=json.dumps({"text": "k" * 100_001}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 413)
        get_predictor.assert_not_called()

    def test_rejects_invalid_json(self) -> None:
        response = self.client.post(
            "/api/translate/",
            data="{",
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json())

    def test_rejects_missing_or_non_string_text(self) -> None:
        for payload in ({}, {"text": 12}):
            with self.subTest(payload=payload):
                response = self.client.post(
                    "/api/translate/",
                    data=json.dumps(payload),
                    content_type="application/json",
                )

                self.assertEqual(response.status_code, 400)

    def test_rejects_non_json_content_type(self) -> None:
        response = self.client.post(
            "/api/translate/",
            data="text=k",
            content_type="application/x-www-form-urlencoded",
        )

        self.assertEqual(response.status_code, 415)

    def test_only_accepts_post(self) -> None:
        response = self.client.get("/api/translate/")

        self.assertEqual(response.status_code, 405)

    def test_converter_page_and_assets_are_available(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Roman Nepali")
        self.assertContains(response, 'id="roman-input"')
        for asset in ("styles.css", "app.js"):
            self.assertEqual(self.client.get(f"/visuals/{asset}").status_code, 200)


class RealEngineTests(TestCase):
    """Exercise the API with the real model."""

    def _send(self, method: str, url: str, **payload):
        return getattr(self.client, method)(
            url, data=json.dumps(payload), content_type="application/json"
        )

    def _best(self, word: str, previous: str = "") -> str:
        response = self._send("post", "/api/suggest/", word=word, previous=previous)
        return response.json()["suggestions"][0]

    def test_health(self) -> None:
        self.assertEqual(self.client.get("/api/health/").json(), {"status": "ok"})

    def test_translates_sentences(self) -> None:
        response = self._send("post", "/api/translate/", text="k xa khabar?")
        self.assertEqual(response.json(), {"translation": "के छ खबर?"})

    def test_suggestions_use_the_previous_word(self) -> None:
        self.assertEqual(self._best("ma"), "म")
        self.assertEqual(self._best("ma", "ghar"), "मा")

    def test_suggest_rejects_bad_input(self) -> None:
        for payload in ({}, {"word": 1}, {"word": "k", "limit": 0}, {"word": "k", "limit": "5"}):
            with self.subTest(payload=payload):
                self.assertEqual(self._send("post", "/api/suggest/", **payload).status_code, 400)
        self.assertEqual(self._send("post", "/api/suggest/", word="k" * 101).status_code, 413)

    def test_learned_word_wins_persists_and_can_be_forgotten(self) -> None:
        self.addCleanup(lambda: views.get_predictor().forget("sagar"))
        before = self._best("sagar")
        self._send("post", "/api/words/", roman="Sagar", devanagari="सागर्")
        self.assertEqual(self._best("sagar"), "सागर्")
        with patch.object(views, "_engine", None):  # as after a restart
            self.assertEqual(self._best("sagar"), "सागर्")
        self._send("delete", "/api/words/", roman="sagar")
        self.assertEqual(self._best("sagar"), before)

    def test_other_websites_cannot_post(self) -> None:
        response = self.client.post(
            "/api/words/", data='{"roman":"a","devanagari":"b"}', content_type="text/plain"
        )
        self.assertEqual(response.status_code, 415)
