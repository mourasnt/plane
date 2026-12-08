# Copyright (c) 2023-present Plane Software, Inc. and contributors
# SPDX-License-Identifier: AGPL-3.0-only
# See the LICENSE file for details.

from unittest.mock import MagicMock

import httpx
import openai
import pytest

from plane.app.views.external import base as llm_base
from plane.app.views.external.base import (
    LLMConfigurationError,
    SUPPORTED_PROVIDERS,
    get_llm_config,
    get_llm_response,
)

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


@pytest.fixture(autouse=True)
def _llm_env(settings, monkeypatch):
    # Read the configuration from the environment instead of the database
    settings.SKIP_ENV_VAR = False
    monkeypatch.setenv("LLM_API_KEY", "nvapi-test-key")
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("LLM_MODEL", NVIDIA_MODEL)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)


def _http_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code, request=httpx.Request("POST", "http://llm.test/v1/chat/completions"))


@pytest.mark.unit
class TestLLMProviderResolution:
    def test_nvidia_provider_targets_the_nim_endpoint(self):
        config = get_llm_config()

        assert config.provider_name == "NVIDIA"
        assert config.base_url == NVIDIA_BASE_URL
        assert config.model == NVIDIA_MODEL
        assert config.api_key == "nvapi-test-key"

    def test_model_outside_the_curated_list_is_accepted(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "acme/experimental-model")

        assert get_llm_config().model == "acme/experimental-model"

    def test_empty_model_falls_back_to_the_provider_default(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "")

        assert get_llm_config().model == SUPPORTED_PROVIDERS["nvidia"].default_model

    def test_configured_base_url_overrides_the_provider_default(self, monkeypatch):
        monkeypatch.setenv("LLM_BASE_URL", " http://nim.internal:8000/v1/ ")

        assert get_llm_config().base_url == "http://nim.internal:8000/v1"

    def test_custom_provider_requires_a_base_url(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "custom")

        with pytest.raises(LLMConfigurationError, match="Base URL"):
            get_llm_config()

    def test_custom_provider_uses_the_configured_base_url(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "custom")
        monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")

        config = get_llm_config()

        assert config.provider_name == "Custom"
        assert config.base_url == "http://localhost:11434/v1"

    def test_non_http_base_url_is_rejected(self, monkeypatch):
        monkeypatch.setenv("LLM_BASE_URL", "file:///etc/passwd")

        with pytest.raises(LLMConfigurationError, match="http"):
            get_llm_config()

    def test_missing_api_key_is_reported(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "")

        with pytest.raises(LLMConfigurationError, match="API key"):
            get_llm_config()

    def test_unknown_provider_is_reported(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "acme")

        with pytest.raises(LLMConfigurationError, match="Unsupported"):
            get_llm_config()


@pytest.mark.unit
class TestLLMResponse:
    def test_client_is_built_with_the_provider_base_url(self, monkeypatch):
        captured = {}
        client = MagicMock()
        client.chat.completions.create.return_value.choices[0].message.content = "hello"

        def build_client(**kwargs):
            captured.update(kwargs)
            return client

        monkeypatch.setattr(llm_base, "OpenAI", build_client)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert error is None
        assert text == "hello"
        assert captured["base_url"] == NVIDIA_BASE_URL
        assert captured["api_key"] == "nvapi-test-key"
        assert captured["max_retries"] == 1
        assert captured["timeout"] == llm_base.DEFAULT_LLM_TIMEOUT_SECONDS

    def test_invalid_timeout_env_falls_back_to_the_default(self, monkeypatch):
        monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "not-a-number")

        assert llm_base.get_llm_timeout() == llm_base.DEFAULT_LLM_TIMEOUT_SECONDS

    def test_configured_timeout_is_used(self, monkeypatch):
        monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "5")

        assert llm_base.get_llm_timeout() == 5.0

    def test_authentication_error_is_readable(self, monkeypatch):
        def raise_auth_error(**kwargs):
            raise openai.AuthenticationError("Invalid API key", response=_http_response(401), body=None)

        monkeypatch.setattr(llm_base, "OpenAI", raise_auth_error)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert text is None
        assert error == "Invalid API key for NVIDIA"

    def test_forbidden_is_reported_as_an_invalid_key(self, monkeypatch):
        # NVIDIA answers a bad key with 403 "Authorization failed"
        def raise_forbidden(**kwargs):
            raise openai.PermissionDeniedError(
                "Authorization failed",
                response=_http_response(403),
                body={"detail": "Authorization failed"},
            )

        monkeypatch.setattr(llm_base, "OpenAI", raise_forbidden)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert text is None
        assert error == "Invalid API key for NVIDIA (Authorization failed)"

    def test_forbidden_without_body_keeps_the_generic_message(self, monkeypatch):
        def raise_forbidden(**kwargs):
            raise openai.PermissionDeniedError("Forbidden", response=_http_response(403), body=None)

        monkeypatch.setattr(llm_base, "OpenAI", raise_forbidden)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert text is None
        assert error == "Invalid API key for NVIDIA"

    def test_retired_model_reports_the_provider_detail(self, monkeypatch):
        detail = "The model 'meta/llama-3.3-70b-instruct' has reached its end of life"

        def raise_gone(**kwargs):
            raise openai.APIStatusError(
                "Gone",
                response=_http_response(410),
                body={"title": "Gone", "status": 410, "detail": detail},
            )

        monkeypatch.setattr(llm_base, "OpenAI", raise_gone)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert text is None
        assert "410" in error
        assert "end of life" in error

    def test_connection_error_mentions_the_endpoint(self, monkeypatch):
        def raise_connection_error(**kwargs):
            raise openai.APIConnectionError(request=httpx.Request("POST", NVIDIA_BASE_URL))

        monkeypatch.setattr(llm_base, "OpenAI", raise_connection_error)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert text is None
        assert NVIDIA_BASE_URL in error

    def test_timeout_is_reported(self, monkeypatch):
        def raise_timeout(**kwargs):
            raise openai.APITimeoutError(request=httpx.Request("POST", NVIDIA_BASE_URL))

        monkeypatch.setattr(llm_base, "OpenAI", raise_timeout)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert text is None
        assert "timed out" in error.lower()

    def test_rejected_request_surfaces_the_provider_message(self, monkeypatch):
        def raise_bad_request(**kwargs):
            raise openai.BadRequestError(
                "model `meta/unknown` not found",
                response=_http_response(400),
                body={"error": "model `meta/unknown` not found"},
            )

        monkeypatch.setattr(llm_base, "OpenAI", raise_bad_request)

        text, error = get_llm_response("Summarize", "the issue", get_llm_config())

        assert text is None
        assert "not found" in error


@pytest.mark.unit
class TestInstanceAIConfigurationKeys:
    def test_base_url_is_an_instance_configuration(self):
        from plane.utils.instance_config_variables import instance_config_variables

        keys = {item["key"] for item in instance_config_variables}

        assert "LLM_BASE_URL" in keys
        assert "LLM_PROVIDER" in keys
