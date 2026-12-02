import json
from unittest.mock import Mock, patch

from django.test import SimpleTestCase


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
        from django.contrib.staticfiles import finders

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Roman Nepali")
        self.assertContains(response, 'id="roman-input"')
        self.assertIsNotNone(finders.find("styles.css"))
        self.assertIsNotNone(finders.find("app.js"))
