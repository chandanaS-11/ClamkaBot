import unittest
from unittest.mock import patch

import requests
from fastapi import HTTPException

import mistral_client


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self.payload = payload
        self.text = text

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class GroqResponseTests(unittest.TestCase):
    def test_empty_model_content_raises_http_error(self):
        response = FakeResponse(
            payload={"choices": [{"message": {"content": "```sql\n```"}}]}
        )
        with patch.object(mistral_client, "_api_key", "test-key"), patch.object(
            mistral_client.requests, "post", return_value=response
        ):
            with self.assertRaises(HTTPException) as raised:
                mistral_client.call_mistral("prompt")

        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("empty response", raised.exception.detail)

    def test_api_request_error_is_reported_as_gateway_error(self):
        with patch.object(mistral_client, "_api_key", "test-key"), patch.object(
            mistral_client.requests,
            "post",
            side_effect=requests.exceptions.RequestException("connection failed"),
        ):
            with self.assertRaises(HTTPException) as raised:
                mistral_client.call_mistral("prompt")

        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("request failed", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
