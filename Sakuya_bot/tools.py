"""Tool registry for AI commands.

Exposes a small set of safe side-effect functions the LLM can invoke
through Ollama's native tool calling. Each tool has a JSON schema the
model can reason about and a Python implementation that returns a
string (the tool result the model sees).

Safety: only explicitly safe tools are here. Anything that can execute
arbitrary code, launch arbitrary apps, or write to arbitrary paths
belongs behind a whitelist in a future version — do not add it blindly.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Tool model
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    """A callable the LLM can invoke."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the args
    fn: Callable[..., str]      # returns a string result


# ---------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------

def _open_url(url: str) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    ok = webbrowser.open(url)
    return f"Opened {url}" if ok else f"Failed to open {url}"


def _web_search(query: str) -> str:
    url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
    ok = webbrowser.open(url)
    if not ok:
        return f"Failed to open search for {query!r}"
    return f"Searched the web for {query!r}"


def _get_datetime() -> str:
    now = datetime.now()
    return now.strftime("%A, %B %d, %Y at %H:%M")


# ---------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------

TOOLS: tuple[Tool, ...] = (
    Tool(
        name="open_url",
        description=(
            "Open a URL in the user's default web browser. "
            "Use for 'open youtube', 'go to wikipedia', 'show me example.com'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to open. May omit the scheme.",
                }
            },
            "required": ["url"],
        },
        fn=_open_url,
    ),
    Tool(
        name="web_search",
        description=(
            "Open a Google search for a query in the browser. "
            "Use when the user asks to search or look something up online."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query.",
                }
            },
            "required": ["query"],
        },
        fn=_web_search,
    ),
    Tool(
        name="get_datetime",
        description=(
            "Return the current local date and time. Use for 'what time is it', "
            "'what's today's date', 'what day is it'."
        ),
        parameters={
            "type": "object",
            "properties": {},
        },
        fn=_get_datetime,
    ),
)


# ---------------------------------------------------------------------
# Ollama schema + execution
# ---------------------------------------------------------------------

def get_tool_schemas(tools: tuple[Tool, ...] = TOOLS) -> list[dict]:
    """Converts Tool objects to Ollama's OpenAI-compatible schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def execute_tool(
    name: str,
    arguments: dict[str, Any],
    registry: dict[str, Tool],
) -> str:
    """Runs one tool call and returns its string result.

    Never raises: errors are caught and returned as the tool result
    so the model can recover or apologise instead of crashing the turn.
    """
    tool = registry.get(name)
    if tool is None:
        logger.warning("Model called unknown tool %r", name)
        return f"Error: unknown tool {name!r}"
    try:
        return tool.fn(**arguments)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Tool %s failed", name)
        return f"Error executing {name}: {exc}"