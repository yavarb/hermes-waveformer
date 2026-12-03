"""Unit tests for the Waveformer Hermes model provider plugin."""

from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _install_stub_providers():
    registered = []

    class ProviderProfile:
        default_max_tokens = None

        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = lambda p: registered.append(p)
    base_mod = types.ModuleType("providers.base")
    base_mod.ProviderProfile = ProviderProfile

    sys.modules["providers"] = providers_mod
    sys.modules["providers.base"] = base_mod
    return registered


class TestWaveformerPlugin(unittest.TestCase):
    def setUp(self):
        self.registered = _install_stub_providers()
        sys.modules.pop("hermes_waveformer_test", None)
        spec = importlib.util.spec_from_file_location(
            "hermes_waveformer_test", PLUGIN_DIR / "__init__.py"
        )
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def test_registers_profile(self):
        self.assertEqual(len(self.registered), 1)
        profile = self.registered[0]
        self.assertEqual(profile.name, "waveformer")
        self.assertEqual(profile.base_url, "https://api.waveformer.ai/v1")
        self.assertIn("WAVEFORMER_API_KEY", profile.env_vars)
        self.assertEqual(profile.default_aux_model, "waveformer/deepseek-v4.1-flash")

    def test_filters_and_extracts_limits(self):
        sample = {
            "data": [
                {
                    "id": "waveformer/kimi-k3.1-pro",
                    "available": True,
                    "is_ready": True,
                    "capabilities": ["chat", "tool_calling", "reasoning"],
                    "context_length": 1_048_576,
                    "max_output_tokens": 262_144,
                },
                {
                    "id": "waveformer/no-tools",
                    "available": True,
                    "is_ready": True,
                    "capabilities": ["chat"],
                    "context_length": 128_000,
                },
                {
                    "id": "waveformer/offline",
                    "available": False,
                    "is_ready": False,
                    "capabilities": ["chat", "tool_calling"],
                },
            ]
        }
        profile = self.mod.waveformer
        with mock.patch.object(profile, "_load_catalog", return_value={m["id"]: m for m in sample["data"]}):
            models = profile.fetch_models()
            self.assertEqual(models, ["waveformer/kimi-k3.1-pro"])
            self.assertEqual(profile.get_model_context_length("waveformer/kimi-k3.1-pro"), 1_048_576)

    def test_fallback_limits_when_offline(self):
        profile = self.mod.waveformer
        with mock.patch.object(profile, "_load_catalog", return_value=None):
            self.assertIsNone(profile.fetch_models())
            self.assertEqual(profile.get_model_context_length("waveformer/kimi-k3.1-pro"), 1_048_576)
            self.assertEqual(profile.get_max_tokens("waveformer/kimi-k3.1-pro"), 262_144)


if __name__ == "__main__":
    unittest.main()
