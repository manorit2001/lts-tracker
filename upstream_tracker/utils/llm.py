# SPDX-License-Identifier: GPL-2.0-only
#
# Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/
# Author: Manorit Chawdhry
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 2 as
# published by the Free Software Foundation.
#
# This program is distributed WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License in LICENSE for more details.

"""
LLM utilities for upstream-tracker.
Provides a simple interface for making LLM calls with automatic retry.
"""

import os
from pathlib import Path
import re
import sys
from dataclasses import dataclass
from threading import Lock
from time import monotonic, sleep

import litellm

litellm.drop_params = True


@dataclass
class LLMConfig:
    """LLM configuration loaded from the local config.py."""

    base_url: str | None
    api_key: str | None
    model: str | None

    @property
    def enabled(self) -> bool:
        return all([self.base_url, self.api_key, self.model])

    def configure(self, local_config):
        self.base_url = getattr(local_config, "ANTHROPIC_BASE_URL", None)
        self.api_key = getattr(local_config, "LLM_API_KEY", None)
        self.model = getattr(local_config, "LLM_MODEL", None)


# Global config instance
config = LLMConfig(None, None, None)
_last_request_started = None
_request_lock = Lock()
_response_log_lock = Lock()
RESPONSE_LOG = Path(__file__).resolve().parents[2] / ".upstream-tracker-cache" / "llm-responses.jsonl"


FATAL_ERRORS = (
    litellm.exceptions.BadRequestError,
    litellm.exceptions.AuthenticationError,
    litellm.exceptions.NotFoundError,
)


def llm_call(
    prompt: str,
    *,
    max_tokens: int = 100,
    temperature: float = 0.3,
    max_retries: int = 3,
    timeout: int = 30,
    min_interval: float = 0,
    caching: bool = True,
    log_response: bool = False,
    thinking: bool = False,
    thinking_budget: int = 5000,
) -> str | None:
    """
    Make an LLM call with automatic retry and exponential backoff.

    Args:
        prompt: The prompt to send
        max_tokens: Maximum tokens in response (default: 100)
        temperature: Sampling temperature (default: 0.3)
        max_retries: Number of retry attempts (default: 3)
        timeout: Request timeout in seconds (default: 30)
        min_interval: Minimum seconds between request starts, including retries
        caching: Allow LiteLLM response caching
        log_response: Append the public LLM response, including reasoning, to the log
        thinking: Enable extended thinking mode (default: False)
        thinking_budget: Max tokens for thinking when enabled (default: 5000)

    Returns:
        Response text, or None if disabled/failed.

    Raises:
        SystemExit: On fatal configuration errors (bad model, auth failure).
    """
    if not config.enabled:
        return None

    kwargs = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "api_base": config.base_url,
        "api_key": config.api_key,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "caching": caching,
    }
    if min_interval:
        kwargs["num_retries"] = 0

    if thinking:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    else:
        kwargs["temperature"] = temperature

    global _last_request_started
    for attempt in range(max_retries):
        with _request_lock:
            if min_interval and _last_request_started is not None:
                delay = min_interval - (monotonic() - _last_request_started)
                if delay > 0:
                    sleep(delay)
            _last_request_started = monotonic()
        try:
            response = litellm.completion(**kwargs)
            if log_response:
                try:
                    with _response_log_lock:
                        RESPONSE_LOG.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                        fd = os.open(RESPONSE_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
                        with os.fdopen(fd, "a", encoding="utf-8") as log:
                            os.fchmod(log.fileno(), 0o600)
                            log.write(response.model_dump_json() + "\n")
                except OSError as error:
                    print(f"Warning: Could not write LLM response log: {error}", file=sys.stderr)
            choice = response.choices[0]
            content = choice.message.content
            if content:
                return content.strip()
            if log_response:
                usage = getattr(response, "usage", None)
                print(
                    f"Warning: LLM returned no answer text: finish_reason={choice.finish_reason}, "
                    f"completion_tokens={getattr(usage, 'completion_tokens', None)}", file=sys.stderr,
                )
            return None

        except FATAL_ERRORS as e:
            print(f"FATAL: LLM configuration error: {e}", file=sys.stderr)
            sys.exit(1)

        except Exception as e:
            if attempt < max_retries - 1:
                sleep_time = 2 ** (attempt + 1)
                print(
                    f"LLM retry {attempt + 1}/{max_retries} after {sleep_time}s: {e}",
                    file=sys.stderr,
                )
                sleep(sleep_time)
            else:
                print(
                    f"LLM failed after {max_retries} attempts: {e}",
                    file=sys.stderr,
                )
                return None


def parse_field(text: str, field: str, options) -> str:
    """Return a configured label, or Unknown when the response does not match."""
    match = re.search(rf"^[ \t]*{re.escape(field)}:[ \t]*([^\r\n]+)", text, re.IGNORECASE | re.MULTILINE)
    if match:
        label = match[1].strip().casefold()
        for option in options:
            if option.casefold() == label:
                return option
        if label == "unknown":
            return "Unknown"
    print(f"Warning: Invalid '{field}' in LLM response", file=sys.stderr)
    return "Unknown"
