"""AI layer: context, personality, and queries to Ollama."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import ollama

from config import AIConfig
from historial import ChatHistory, Message
from tools import TOOLS, execute_tool, get_tool_schemas

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def read_personality(path: Path) -> str | None:
    try:
        content = path.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError):
        return None
    return content or None


def resolve_dates(history: ChatHistory, dates: tuple[str, ...]) -> list[str]:
    if dates:
        return list(dates)
    recent = history.most_recent_date()
    if recent is None:
        logger.info("No previous history. Starting a fresh session.")
        return []
    logger.info("Automatic mode: loading the most recent date (%s).", recent)
    return [recent]


def trim_context(context: list[Message], max_pairs: int) -> list[Message]:
    """Keeps the first 'system' message (if any) plus the last N (user/assistant) pairs.

    Only the first system message is kept: multiple system prompts in
    a single context are unusual and Ollama does not guarantee an order
    for them. Keeping one makes the behaviour deterministic.
    """
    if max_pairs <= 0:
        return context
    system = [m for m in context if m["role"] == "system"][:1]
    rest = [m for m in context if m["role"] != "system"]
    limit = max_pairs * 2
    if len(rest) <= limit:
        return context
    return system + rest[-limit:]

def query_model_raw(
    context: list[Any],
    config: AIConfig,
    *,
    tools: list[dict] | None = None,
    client: Optional[ollama.Client] = None,
) -> object:
    """Calls Ollama and returns the raw ChatResponse (keeps tool_calls).

    Shared retry logic with `query_model`. Callers that don't need
    tool_calls should use `query_model` instead.
    """
    if client is None:
        client = ollama.Client(timeout=config.request_timeout)

    kwargs: dict[str, Any] = dict(
        model=config.model,
        messages=context,
        stream=False,
        think=config.think,
        keep_alive=config.keep_alive,
        options={
            "temperature": config.temperature,
            "num_ctx": config.num_ctx,
            "num_gpu": config.num_gpu,
            "num_predict": config.num_predict,
        },
    )
    if tools:
        kwargs["tools"] = tools

    total_attempts = config.request_retries + 1
    for attempt in range(total_attempts):
        try:
            return client.chat(**kwargs)
        except ollama.RequestError as exc:
            remaining = config.request_retries - attempt
            if remaining > 0:
                logger.warning(
                    "Ollama request failed (%s); retrying (attempt %d of %d).",
                    exc, attempt + 2, total_attempts,
                )
                continue
            logger.error(
                "Ollama request failed after %d attempt(s): %s",
                attempt + 1, exc,
            )
            raise
    raise RuntimeError("unreachable")  # keep type checkers happy


def query_model(
    context: list[Message],
    config: AIConfig,
    *,
    client: Optional[ollama.Client] = None,
) -> str:
    """Sends `context` to Ollama and returns the assistant's text.

    No tool calling here — use `AIConnection.respond` if you want tools.
    """
    response = query_model_raw(context, config, client=client)
    content = _extract_message_content(response)
    if not isinstance(content, str):
        raise RuntimeError(
            f"Ollama returned an unexpected response: {response!r}"
        )
    return content


def _extract_message_content(response: object) -> object:
    """Pulls `message.content` out of an ollama response.

    ollama-python >= 0.4 returns a pydantic `ChatResponse` where
    `message` and `content` are attributes; older versions and test
    mocks typically return plain dicts. Support both so the same code
    works against a live server and against stubbed responses.
    """
    message = getattr(response, "message", None)
    if message is not None:
        return getattr(message, "content", None)
    if isinstance(response, dict):
        message_dict = response.get("message")
        if isinstance(message_dict, dict):
            return message_dict.get("content")
    return None


# ---------------------------------------------------------------------
# Main facade
# ---------------------------------------------------------------------

class AIConnection:
    """Holds the session context and queries Ollama."""

    def __init__(
        self,
        history: ChatHistory,
        config: AIConfig,
        *,
        client: Optional[ollama.Client] = None,
    ) -> None:
        self.history = history
        self.config = config
        self._client = client or ollama.Client(timeout=config.request_timeout)
        self.context: list[Message] = self._build_initial_context()

    def _build_initial_context(self) -> list[Message]:
        personality = read_personality(self.config.personality_file)
        context: list[Message] = [
            {
                "role": "system",
                "content": personality or self.config.system_prompt,
            }
        ]
        dates = resolve_dates(self.history, self.config.dates_to_remember)
        context.extend(self.history.messages_from_dates(dates))
        return context

    def respond(self, user_input: str) -> str:
        """Adds 'user_input', queries Ollama, persists the pair."""
        self.context.append({"role": "user", "content": user_input})
        context_to_send = trim_context(self.context, self.config.max_context_pairs)
        try:
            if self.config.tools_enabled:
                response_text = self._respond_with_tools(context_to_send)
            else:
                response_text = query_model(
                    context_to_send, self.config, client=self._client
                )
        except Exception:
            self.context.pop()  # discard the failed turn
            raise
        self.context.append({"role": "assistant", "content": response_text})
        self.history.add_interaction(user_input, response_text)
        return response_text

    def _respond_with_tools(self, base_context: list[Any]) -> str:
        """Loop until the model produces plain text (or iteration limit).

        Intermediate messages (assistant tool_calls + tool results) stay
        local — they don't pollute `self.context` or the on-disk history.
        Only the user prompt and the final text reply are persisted.
        """
        tool_schemas = get_tool_schemas(TOOLS)
        registry = {t.name: t for t in TOOLS}
        messages: list[Any] = list(base_context)

        for iteration in range(self.config.tool_iterations_max):
            response = query_model_raw(
                messages, self.config,
                tools=tool_schemas, client=self._client,
            )
            message = response.message
            tool_calls = getattr(message, "tool_calls", None) or []

            if not tool_calls:
                content = getattr(message, "content", None)
                if not isinstance(content, str):
                    raise RuntimeError(
                        f"Ollama returned an unexpected response: {response!r}"
                    )
                return content

            # Echo the assistant's tool_calls message back to the model.
            messages.append(message)

            for tc in tool_calls:
                fn = getattr(tc, "function", None)
                name = getattr(fn, "name", None)
                arguments = getattr(fn, "arguments", {}) if fn else {}

                if isinstance(arguments, str):
                    arguments = json.loads(arguments) if arguments else {}
                if not isinstance(arguments, dict):
                    arguments = {}

                logger.info("Tool call: %s(%s)", name, arguments)
                result = execute_tool(name or "", arguments, registry)
                logger.info("Tool result: %s", result)

                messages.append({
                    "role": "tool",
                    "tool_name": name or "",
                    "content": result,
                })

        logger.warning(
            "Tool loop hit max iterations (%d)",
            self.config.tool_iterations_max,
        )
        return "Sorry, I got stuck trying to do that. Could you rephrase?"