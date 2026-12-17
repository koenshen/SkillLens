"""Opt-in traces of SkillLens model calls, before response adaptation."""
from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from uuid import uuid4

_scope = ContextVar("skilllens_trace", default=None)
_write_lock = threading.Lock()
_REQUEST_FIELDS = (
    "model", "messages", "instructions", "input", "tools", "tool_choice", "temperature",
    "max_tokens", "max_completion_tokens", "max_output_tokens", "reasoning", "reasoning_effort",
)


@contextmanager
def trace_calls(role: Literal["target", "optimizer"], stage: str):
    """Each asyncio task inherits the caller's role, even with identical model names."""
    token = _scope.set((role, stage))
    try:
        yield
    finally:
        _scope.reset(token)


def _serialize(value):
    if isinstance(value, SimpleNamespace):
        return vars(value)
    return value.model_dump(exclude_unset=True)


def _chat_answer(response) -> dict:
    choice = response.choices[0]
    message = choice.message
    thinking = getattr(message, "reasoning_content", None)
    answer = {
        "content": message.content,
        "reasoning_content": thinking if thinking is not None else getattr(message, "reasoning", None),
        "finish_reason": getattr(choice, "finish_reason", None),
    }
    for name in ("tool_calls", "thinking", "reasoning_details", "refusal"):
        value = getattr(message, name, None)
        if value is not None:
            answer[name] = value
    return answer


def _responses_answer(response) -> dict:
    output = getattr(response, "output", None) or []
    texts = [part.text for item in output if item.type == "message"
             for part in (item.content or []) if part.type == "output_text"]
    summaries = [part for item in output if item.type == "reasoning"
                 for part in (item.summary or [])]
    calls = [item for item in output if item.type == "function_call"]
    answer = {
        "content": "".join(texts),
        "reasoning_content": getattr(response, "reasoning_content", None),
        "finish_reason": getattr(response, "status", None),
    }
    if summaries:
        answer["reasoning_summary"] = summaries
    if calls:
        answer["tool_calls"] = calls
    return answer


def _append(path: Path, record: dict) -> None:
    line = json.dumps(record, default=_serialize, ensure_ascii=False, separators=(",", ":")) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    with _write_lock:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as stream:
            stream.write(line)


def record_success(request: dict, response) -> None:
    """Write one row per SDK result, including every tool round and JSON retry."""
    scope = _scope.get()
    directory = os.environ.get("LLM_TRACE_DIR")
    if not directory or not scope:
        return
    role, stage = scope
    try:
        _append(Path(directory) / f"{role}.jsonl", {
            "method": "SkillLens",
            "call_id": uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "response_id": getattr(response, "id", None),
            "model": getattr(response, "model", None) or request["model"],
            "role": role,
            "stage": stage,
            "request": {key: request[key] for key in _REQUEST_FIELDS if key in request},
            "response": _chat_answer(response) if "messages" in request else _responses_answer(response),
            "usage": getattr(response, "usage", None),
        })
    except Exception as exc:
        # This runs under the client's retry decorator. Never retry a paid call for a trace failure.
        with suppress(Exception):
            logging.getLogger(__name__).warning("LLM trace write failed (%s): %s", role, type(exc).__name__)
