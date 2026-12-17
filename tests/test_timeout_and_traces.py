"""Exercise fixed benchmarks offline, replacing only the data and SDK endpoints."""
import asyncio
import json
import logging
import random
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat import ChatCompletion

from skilllens import searchqa, trace_recorder
from skilllens.benchmarks import bird
from skilllens.client.openai_client import LLMClient, LLMConfig


def test_shared_sql_deadline(tmp_path, monkeypatch):
    db = tmp_path / "sample.sqlite"
    db.touch()
    gold = "WITH RECURSIVE x(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM x WHERE n<1000) SELECT sum(n) FROM x"

    def grade(timeout=None):
        # The first progress check is in the gold query, 35s after starting the pair.
        clock = iter([0.0])
        monkeypatch.setattr(bird, "time", NS(monotonic=lambda: next(clock, 35.0)))
        return bird.score_response("SELECT 500500", gold, db, timeout)

    monkeypatch.delenv("BIRD_SQL_TIMEOUT", raising=False)
    assert bird.sql_timeout() == 30
    assert grade()["exec_error"].startswith("gold SQL:")
    monkeypatch.setenv("BIRD_SQL_TIMEOUT", "300")
    assert grade()["ex"] == 1
    assert grade(30)["exec_status"] == "timeout"
    for bad in ("", "-1", "0", "nan", "inf", "bad"):
        monkeypatch.setenv("BIRD_SQL_TIMEOUT", bad)
        with pytest.raises(ValueError, match="BIRD_SQL_TIMEOUT"):
            grade()
    assert grade(300)["ex"] == 1


USAGE = {"prompt_tokens": 8, "completion_tokens": 7, "total_tokens": 15,
         "completion_tokens_details": {"reasoning_tokens": 4}, "provider": {"cache_hits": 2}}


def completion(text=None, tool=None, **args):
    message = {"role": "assistant", "content": text, "reasoning_content": "推理\ntext"}
    if tool:
        message["tool_calls"] = [{"type": "function", "id": "call-" + tool,
                                  "function": {"name": tool, "arguments": json.dumps(args)}}]
    return ChatCompletion.model_validate({
        "model": "served", "id": "reply", "created": 0, "object": "chat.completion", "usage": USAGE,
        "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": message}],
    })


@pytest.mark.parametrize("effort", [None, "", "low", "medium", "high", "max"])
def test_fixed_bird_run_traces_every_response(tmp_path, monkeypatch, capsys, effort):
    if effort is None:
        monkeypatch.delenv("REASONING_EFFORT", raising=False)
    else:
        monkeypatch.setenv("REASONING_EFFORT", effort)
    out = tmp_path / "result"
    traces = out / "traces"
    monkeypatch.setenv("BIRD_SQL_TIMEOUT", "300")
    monkeypatch.setenv("LLM_TRACE_DIR", str(traces))
    monkeypatch.setenv("OPENAI_API_KEY", "private-key")
    db = bird.database_path(tmp_path, "tiny")
    db.parent.mkdir()
    db.touch()
    item = dict(question="Q", prompt="Write SQL.", db_id="tiny", SQL="SELECT 1")
    splits = {s: [dict(item, id=s + str(i)) for i in range(n)] for s, n in [("train", 11), ("val", 1), ("test", 1)]}
    target = AsyncMock(return_value=completion("SELECT 1"))
    # 11 maps with one invalid JSON reply, two intermediate merges and two tool rounds.
    optimizer = AsyncMock(side_effect=[
        completion("invalid"), *[completion("{}") for _ in range(13)],
        completion(tool="add_skill", name="tiny", description="Example", body="Guidance"),
        completion(tool="finish_extraction", summary="done"),
    ])
    clients = [NS(chat=NS(completions=NS(create=create))) for create in (target, optimizer)]
    args = ["--benchmark", "bird", "--db-root", str(tmp_path), "--output", str(out),
            "--provider", "openai", "--api-style", "chat", "--target-model", "same", "--extract-model", "same"]
    with (patch.object(searchqa, "load_splits", return_value=splits),
          patch("skilllens.cli.extract.LLMClient", LLMClient),
          patch.object(logging.root, "handlers", logging.root.handlers.copy()),
          patch.object(LLMClient, "_build_client", side_effect=clients) as build,
          patch.object(bird, "score_response", wraps=bird.score_response) as score):
        searchqa.main([*args, "--check"])
        build.assert_not_called()
        assert not out.exists()
        searchqa.main(args)
    assert "BIRD_SQL_TIMEOUT=300" in capsys.readouterr().out
    assert [c.kwargs["timeout"] for c in score.call_args_list] == [300] * 13
    assert "Guidance" in (out / "skill.md").read_text()
    ids = set()
    for role, endpoint, stages in [
        ("target", target, ["train"] * 11 + ["val", "test"]),
        ("optimizer", optimizer, ["map"] * 12 + ["intermediate_reduce"] * 2 + ["final_reduce"] * 2),
    ]:
        raw = (traces / f"{role}.jsonl").read_text()
        assert "private-key" not in raw
        rows = [json.loads(line) for line in raw.splitlines()]
        assert [r["stage"] for r in rows] == stages
        for row, call in zip(rows, endpoint.await_args_list, strict=True):
            assert row["role"] == role and row["method"] == "SkillLens"
            assert row["response_id"] == "reply" and row["model"] == "served"
            if effort == "":
                assert "reasoning_effort" not in call.kwargs
            else:
                assert call.kwargs["reasoning_effort"] == ("medium" if effort is None else effort)
            assert row["request"] == call.kwargs and row["usage"] == USAGE
            assert row["response"]["reasoning_content"] == "推理\ntext"
            ids.add(row["call_id"])
    assert len(ids) == 29
    assert rows[0]["response"]["content"] == "invalid"
    assert rows[-2]["response"]["tool_calls"][0]["function"]["name"] == "add_skill"
    assert rows[-1]["request"]["messages"][-1]["tool_call_id"] == "call-add_skill"


def test_sequential_extraction_trace_with_default_snapshot_setting(tmp_path, monkeypatch):
    out = tmp_path / "output"
    config = tmp_path / "sequential.yaml"
    config.write_text("extraction:\n  method: sequential\n")
    monkeypatch.setenv("LLM_TRACE_DIR", str(out / "traces"))
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    splits = {s: [dict(id=s, question="Q", context="passage", answers=["A"])] for s in ("train", "val", "test")}
    target = AsyncMock(return_value=completion("<answer>A</answer>"))
    optimizer = AsyncMock(side_effect=[
        completion(tool="add_skill", name="tiny", description="Example", body="Guidance"),
        completion(tool="finish_extraction", summary="done"),
    ])
    clients = [NS(chat=NS(completions=NS(create=fn))) for fn in (target, optimizer)]
    with (patch.object(searchqa, "load_splits", return_value=splits),
          patch("skilllens.cli.extract.LLMClient", LLMClient),
          patch.object(logging.root, "handlers", logging.root.handlers.copy()),
          patch.object(LLMClient, "_build_client", side_effect=clients)):
        searchqa.main(["--benchmark", "searchqa", "--output", str(out), "--extract-config", str(config),
                       "--provider", "openai", "--api-style", "chat", "--target-model", "same",
                       "--extract-model", "same"])
    entries = [json.loads(line) for line in (out / "traces/optimizer.jsonl").read_text().splitlines()]
    assert [entry["stage"] for entry in entries] == ["sequential", "sequential"]
    assert "Guidance" in (out / "skill.md").read_text()


def test_concurrent_roles_and_request_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_TRACE_DIR", str(tmp_path))
    response = completion("ok")
    request = {"model": "same", "messages": [], "api_key": "secret", "extra_headers": {"auth": "secret"}}

    async def call(role):
        with trace_recorder.trace_calls(role, "shared"):
            await asyncio.sleep(0)
            trace_recorder.record_success(request, response)
        trace_recorder.record_success(request, response)  # no trace outside scope

    async def both():
        await asyncio.gather(call("target"), call("optimizer"))

    asyncio.run(both())
    for role in ("target", "optimizer"):
        row = json.loads((tmp_path / f"{role}.jsonl").read_text())
        assert row["request"] == {"model": "same", "messages": []} and row["role"] == role


def test_responses_api_preserves_summary_and_usage(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_TRACE_DIR", str(tmp_path))
    usage = NS(input_tokens=5, output_tokens=8, output_tokens_details=NS(reasoning_tokens=3))
    output = [NS(type="reasoning", summary=[NS(text="summary")]),
              NS(type="message", content=[NS(type="output_text", text="ok")])]
    create = AsyncMock(return_value=NS(output=output, status="completed", usage=usage))
    with patch.object(LLMClient, "_build_client", return_value=NS(responses=NS(create=create))):
        client = LLMClient(LLMConfig())
    messages = [{"role": "system", "content": "Guide"}, {"role": "user", "content": "Question"}]
    with trace_recorder.trace_calls("optimizer", "map"):
        result = asyncio.run(client.chat_with_usage(messages))
    assert result == ("ok", {"tokens_in": 5, "tokens_out": 8, "reasoning_tokens": 3})
    row = json.loads((tmp_path / "optimizer.jsonl").read_text())
    assert row["request"] == create.await_args.kwargs
    assert row["response"] == {"content": "ok", "reasoning_content": None, "finish_reason": "completed",
                               "reasoning_summary": [{"text": "summary"}]}
    assert row["usage"]["output_tokens_details"]["reasoning_tokens"] == 3


def test_disabled_or_failed_trace_leaves_client_unchanged(tmp_path, monkeypatch):
    create = AsyncMock(return_value=completion("ok"))
    with patch.object(LLMClient, "_build_client", return_value=NS(chat=NS(completions=NS(create=create)))):
        client = LLMClient(LLMConfig(api_style="chat"))
    monkeypatch.delenv("LLM_TRACE_DIR", raising=False)
    with (trace_recorder.trace_calls("target", "test"),
          patch.object(trace_recorder, "_append", side_effect=OSError("disk full")) as append):
        expected = asyncio.run(client.chat_with_usage([]))
        append.assert_not_called()
        monkeypatch.setenv("LLM_TRACE_DIR", str(tmp_path))
        state = random.getstate()
        assert asyncio.run(client.chat_with_usage([])) == expected
        assert random.getstate() == state
        append.assert_called_once()
    assert expected == ("ok", {"tokens_in": 8, "tokens_out": 7, "reasoning_tokens": 0})
    assert create.await_count == 2
