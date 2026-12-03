"""Validate realtime provider selection through the config.set RPC."""

from unittest import TestCase
from unittest.mock import patch

from tui_gateway import server

_KEY = "voice.realtime.provider"


def _set(value):
    return server._methods["config.set"](1, {"key": _KEY, "value": value})


class TestRealtimeProvider(TestCase):
    def test_supported_providers_are_written(self):
        for provider in ("openai", "qwen"):
            with self.subTest(provider=provider), patch.object(server, "_write_config_key") as writer:
                self.assertEqual(_set(provider).get("result"), {"key": _KEY, "value": provider})
                writer.assert_called_once_with(_KEY, provider)

    def test_unknown_provider_is_rejected_without_writing(self):
        with patch.object(server, "_write_config_key") as writer:
            error = _set("other")["error"]

            self.assertEqual(error["code"], 4002)
            self.assertEqual(error["message"], "unknown realtime provider: other; pick openai|qwen")
            writer.assert_not_called()
