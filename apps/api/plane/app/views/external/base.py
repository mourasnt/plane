# Copyright (c) 2023-present Plane Software, Inc. and contributors
# SPDX-License-Identifier: AGPL-3.0-only
# See the LICENSE file for details.

# Python import
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Third party import
import openai
from openai import OpenAI
import requests

from rest_framework import status
from rest_framework.response import Response

# Module import
from plane.app.permissions import ROLE, allow_permission
from plane.app.serializers import ProjectLiteSerializer, WorkspaceLiteSerializer
from plane.db.models import Project, Workspace
from plane.license.utils.instance_value import get_configuration_value
from plane.utils.exception_logger import log_exception

from ..base import BaseAPIView


# A hanging provider should not pin a gunicorn worker for the SDK default of 600s
DEFAULT_LLM_TIMEOUT_SECONDS = 60.0


def get_llm_timeout() -> float:
    """Read the timeout lazily so a bad env value cannot break the app at import time."""
    try:
        return float(os.environ.get("LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS))
    except ValueError:
        return DEFAULT_LLM_TIMEOUT_SECONDS


class LLMConfigurationError(Exception):
    """The instance AI configuration is missing or invalid."""


class LLMProvider:
    """Base class for LLM provider configurations.

    Every supported provider speaks the OpenAI chat completions API, so a provider is
    just a name, an endpoint and (optionally) a default model. `models` documents the
    catalog a provider is known to serve; it is not enforced, because hosted catalogs
    change without notice and a stale list only produces confusing rejections.
    """

    name: str = ""
    base_url: str | None = None
    models: List[str] = []
    default_model: str = ""

    @classmethod
    def get_config(cls) -> Dict[str, str | List[str]]:
        return {
            "name": cls.name,
            "base_url": cls.base_url,
            "models": cls.models,
            "default_model": cls.default_model,
        }


class OpenAIProvider(LLMProvider):
    name = "OpenAI"
    base_url = "https://api.openai.com/v1"
    models = ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o", "o1-mini", "o1-preview"]
    default_model = "gpt-4o-mini"


class NVIDIAProvider(LLMProvider):
    name = "NVIDIA"
    base_url = "https://integrate.api.nvidia.com/v1"
    # Verified against GET /v1/models in Dec 2026. Inspect the catalog at
    # https://build.nvidia.com/models, and note that NVIDIA retires models with a
    # hard 410, so keep this list short and treat it as documentation only.
    models = [
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "moonshotai/kimi-k3.1-pro",
        "z-ai/glm-5.3-flash",
        "mistralai/mistral-large-4-1t-a52b",
    ]
    default_model = "nvidia/nemotron-3.5-lightning-30b-a3b"


class AnthropicProvider(LLMProvider):
    name = "Anthropic"
    # Anthropic serves an OpenAI-compatible surface under /v1
    base_url = "https://api.anthropic.com/v1"
    models = [
        "claude-3-5-sonnet-20240620",
        "claude-3-haiku-20240307",
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
        "claude-2.1",
        "claude-2",
        "claude-instant-1.2",
        "claude-instant-1",
    ]
    default_model = "claude-3-5-sonnet-20240620"


class GeminiProvider(LLMProvider):
    name = "Gemini"
    # Gemini exposes an OpenAI-compatible surface under /v1beta/openai
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    models = ["gemini-pro", "gemini-1.5-pro-latest", "gemini-pro-vision"]
    default_model = "gemini-1.5-pro-latest"


class CustomProvider(LLMProvider):
    """Any other OpenAI-compatible endpoint; the base URL is required."""

    name = "Custom"
    base_url = None
    models = []
    default_model = ""


SUPPORTED_PROVIDERS = {
    "openai": OpenAIProvider,
    "nvidia": NVIDIAProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
    "custom": CustomProvider,
}


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    model: str
    provider_name: str
    base_url: str


def get_llm_config() -> LLMConfig:
    """Resolve the instance AI configuration into something ready to call.

    Raises LLMConfigurationError with a message meant for the instance admin.
    """
    api_key, provider_key, model, base_url = get_configuration_value(
        [
            {
                "key": "LLM_API_KEY",
                "default": os.environ.get("LLM_API_KEY", None),
            },
            {
                "key": "LLM_PROVIDER",
                "default": os.environ.get("LLM_PROVIDER", "openai"),
            },
            {
                "key": "LLM_MODEL",
                "default": os.environ.get("LLM_MODEL", None),
            },
            {
                "key": "LLM_BASE_URL",
                "default": os.environ.get("LLM_BASE_URL", None),
            },
        ]
    )

    provider_key = (provider_key or "openai").strip().lower()
    provider = SUPPORTED_PROVIDERS.get(provider_key)
    if not provider:
        supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise LLMConfigurationError(f"Unsupported LLM provider '{provider_key}'. Supported providers: {supported}.")

    if not api_key:
        raise LLMConfigurationError(f"Missing API key for {provider.name}.")

    resolved_base_url = (base_url or "").strip().rstrip("/") or (provider.base_url or "")
    if not resolved_base_url:
        raise LLMConfigurationError(f"Base URL is required for the {provider.name} provider.")
    if not resolved_base_url.startswith(("http://", "https://")):
        raise LLMConfigurationError("Base URL must start with http:// or https://.")

    resolved_model = (model or "").strip() or provider.default_model
    if not resolved_model:
        raise LLMConfigurationError(f"LLM model is required for {provider.name}.")

    return LLMConfig(
        api_key=api_key,
        model=resolved_model,
        provider_name=provider.name,
        base_url=resolved_base_url,
    )


def _provider_error_detail(exc: openai.APIStatusError) -> str | None:
    """Pull the human-readable message out of the different provider error shapes."""
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None

    for key in ("detail", "message"):
        detail = body.get(key)
        if isinstance(detail, str) and detail:
            return detail

    error = body.get("error")
    if isinstance(error, str) and error:
        return error
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message:
            return message

    return None


def _invalid_key_message(provider_name: str, detail: str | None) -> str:
    message = f"Invalid API key for {provider_name}"
    return f"{message} ({detail})" if detail else message


def get_llm_response(task: str, prompt: str, config: LLMConfig) -> Tuple[str | None, str | None]:
    """Return (text, error). The error is a readable message for the instance admin."""
    final_text = f"{task}\n{prompt or ''}"
    timeout = get_llm_timeout()
    try:
        client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=timeout,
            max_retries=1,
        )
        chat_completion = client.chat.completions.create(
            model=config.model,
            messages=[{"role": "user", "content": final_text}],
        )
        return chat_completion.choices[0].message.content, None
    # APITimeoutError is a subclass of APIConnectionError, so it must come first
    except openai.AuthenticationError:
        return None, _invalid_key_message(config.provider_name, None)
    # NVIDIA answers a bad key with 403, not 401
    except openai.PermissionDeniedError as exc:
        return None, _invalid_key_message(config.provider_name, _provider_error_detail(exc))
    except openai.RateLimitError:
        return None, f"Rate limit exceeded for {config.provider_name}"
    except openai.APITimeoutError:
        return None, f"{config.provider_name} timed out after {timeout:.0f}s"
    except openai.APIConnectionError:
        return None, f"Could not reach {config.provider_name} at {config.base_url}"
    except openai.APIStatusError as exc:
        # Covers 400 (bad model/params), 404 (unknown model) and 410 (retired model)
        detail = _provider_error_detail(exc) or exc.message
        return None, f"{config.provider_name} rejected the request ({exc.status_code}): {detail}"
    except Exception as exc:
        log_exception(exc)
        return None, f"Error occurred while generating response from {config.provider_name}"


class GPTIntegrationEndpoint(BaseAPIView):
    @allow_permission([ROLE.ADMIN, ROLE.MEMBER])
    def post(self, request, slug, project_id):
        try:
            llm_config = get_llm_config()
        except LLMConfigurationError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        task = request.data.get("task", False)
        if not task:
            return Response({"error": "Task is required"}, status=status.HTTP_400_BAD_REQUEST)

        text, error = get_llm_response(task, request.data.get("prompt", False), llm_config)
        if error:
            return Response({"error": error}, status=status.HTTP_502_BAD_GATEWAY)

        workspace = Workspace.objects.get(slug=slug)
        project = Project.objects.get(pk=project_id)

        return Response(
            {
                "response": text,
                "response_html": text.replace("\n", "<br/>"),
                "project_detail": ProjectLiteSerializer(project).data,
                "workspace_detail": WorkspaceLiteSerializer(workspace).data,
            },
            status=status.HTTP_200_OK,
        )


class WorkspaceGPTIntegrationEndpoint(BaseAPIView):
    @allow_permission(allowed_roles=[ROLE.ADMIN, ROLE.MEMBER], level="WORKSPACE")
    def post(self, request, slug):
        try:
            llm_config = get_llm_config()
        except LLMConfigurationError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        task = request.data.get("task", False)
        if not task:
            return Response({"error": "Task is required"}, status=status.HTTP_400_BAD_REQUEST)

        text, error = get_llm_response(task, request.data.get("prompt", False), llm_config)
        if error:
            return Response({"error": error}, status=status.HTTP_502_BAD_GATEWAY)

        return Response(
            {
                "response": text,
                "response_html": text.replace("\n", "<br/>"),
            },
            status=status.HTTP_200_OK,
        )


class UnsplashEndpoint(BaseAPIView):
    def get(self, request):
        (UNSPLASH_ACCESS_KEY,) = get_configuration_value(
            [
                {
                    "key": "UNSPLASH_ACCESS_KEY",
                    "default": os.environ.get("UNSPLASH_ACCESS_KEY"),
                }
            ]
        )
        # Check unsplash access key
        if not UNSPLASH_ACCESS_KEY:
            return Response([], status=status.HTTP_200_OK)

        # Query parameters
        query = request.GET.get("query", False)
        page = request.GET.get("page", 1)
        per_page = request.GET.get("per_page", 20)

        # Let requests encode the caller's values so they cannot add or override parameters.
        params = {"client_id": UNSPLASH_ACCESS_KEY, "page": page, "per_page": per_page}
        if query:
            params["query"] = query
        url = "https://api.unsplash.com/search/photos/" if query else "https://api.unsplash.com/photos/"

        headers = {"Content-Type": "application/json"}

        try:
            resp = requests.get(url=url, params=params, headers=headers, allow_redirects=False, timeout=10)
            return Response(resp.json(), status=resp.status_code)
        except (requests.RequestException, ValueError):
            return Response({"error": "Could not reach Unsplash"}, status=status.HTTP_502_BAD_GATEWAY)
