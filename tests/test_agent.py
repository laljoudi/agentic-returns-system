import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletionMessage

import agent
import evaluate_agent


# A fake model: it asks for the given tools in order and remembers what it was sent.
class FakeLLM:
    def __init__(self, calls):
        self.calls = calls
        self.requests = []
        self.chat = SimpleNamespace(completions=self)  # so llm.chat.completions.create works

    def create(self, messages, tools, **other):
        name, arguments = self.calls[len(self.requests)]
        self.requests.append({"messages": list(messages), "tools": tools})
        message = ChatCompletionMessage.model_validate({"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": name, "arguments": json.dumps(arguments)}}]})
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# A fake MCP server with one tool in its list: each tool returns a fixed answer.
class FakeServer:
    def __init__(self, answers):
        self.answers = answers
        self.called = []

    async def list_tools(self):
        return SimpleNamespace(tools=[SimpleNamespace(
            name="get_order", description="Get an order", input_schema={"type": "object"})])

    async def call_tool(self, name, arguments):
        self.called.append(name)
        text = json.dumps(self.answers[name])
        return SimpleNamespace(is_error=False, content=[SimpleNamespace(text=text)])


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setenv("LLM_PAUSE_SECONDS", "0")


# If the model never decides, the loop stops after 8 steps and escalates.
def test_loop_stops_after_8_steps():
    llm = FakeLLM([("create_ticket", {})] + [("get_order", {})] * 20)
    server = FakeServer({"create_ticket": {"ticket_id": 5}, "get_order": {}, "escalate_ticket": {}})
    result = asyncio.run(agent.run_loop(llm, server, 1, "test"))
    assert len(llm.requests) == 8
    assert (result["decision"], result["ticket_id"]) == ("escalate", 5)
    assert server.called[-1] == "escalate_ticket"


# A refused refund is not a decision: the model must see the error and react.
def test_tool_error_is_passed_back_to_the_model():
    llm = FakeLLM([("create_refund", {"policy_ref": "RET-001.2"}),
                   ("escalate_ticket", {"reason": "Refused, see RET-001.3"})])
    server = FakeServer({"create_refund": {"error": "Day 8 is outside the window"},
                         "escalate_ticket": {"decision": "escalate"}})
    result = asyncio.run(agent.run_loop(llm, server, 1, "test"))
    last_message = llm.requests[1]["messages"][-1]
    assert last_message["role"] == "tool"
    assert "Day 8 is outside the window" in last_message["content"]
    assert (result["decision"], result["policy_ref"]) == ("escalate", "RET-001.3")


# Tools found on the MCP server are sent to the model in the OpenAI format.
def test_tools_are_converted_to_the_openai_format():
    llm = FakeLLM([("escalate_ticket", {"reason": "test"})])
    asyncio.run(agent.run_loop(llm, FakeServer({"escalate_ticket": {"decision": "escalate"}}), 1, "test"))
    assert llm.requests[0]["tools"] == [{"type": "function", "function": {
        "name": "get_order", "description": "Get an order", "parameters": {"type": "object"}}}]


# A 429 becomes one clear message after a single request.
def test_rate_limit_stops_at_once():
    requests = []

    def answer_429(request):
        requests.append(request)
        return httpx.Response(429, json={"error": {"message": "tokens per day (TPD) reached"}})

    llm = openai.OpenAI(base_url="http://fake/v1", api_key="fake", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(answer_429)))
    with pytest.raises(ConnectionError, match="tokens per day"):
        asyncio.run(agent.run_loop(llm, FakeServer({}), 1, "test"))
    assert len(requests) == 1


# The prompt must say that refunds above the limit also go through create_refund.
def test_prompt_uses_create_refund_above_the_limit():
    rules = " ".join(agent.SYSTEM_PROMPT.split())  # ignore line breaks
    assert "always call create_refund, even above 500 SAR" in rules


# The prompt must say to refund only what the customer asked for.
def test_prompt_limits_the_refund_quantity():
    rules = " ".join(agent.SYSTEM_PROMPT.split())
    assert "Refund only the quantity the customer asked for" in rules


# --force runs a saved case again and leaves the first results unchanged.
def test_force_keeps_the_first_results(tmp_path, monkeypatch):
    first, rerun = tmp_path / "results.json", tmp_path / "results_rerun.json"
    first.write_text('{"7": {"decision": "escalate", "reason": "", "policy_ref": null}}')
    before = first.read_text()
    new_result = {"decision": "needs_approval", "reason": "", "policy_ref": "RET-005.1"}
    monkeypatch.setattr(agent, "handle_ticket", lambda *arguments: new_result)
    monkeypatch.setattr(evaluate_agent, "RESULTS_FILE", first)
    monkeypatch.setattr(evaluate_agent, "RERUN_FILE", rerun)
    monkeypatch.setattr(evaluate_agent.shutil, "copytree", lambda *paths: None)
    monkeypatch.setattr(evaluate_agent.shutil, "copy", lambda *paths: None)
    monkeypatch.setattr("sys.argv", ["evaluate_agent.py", "--cases", "7", "--force"])
    monkeypatch.setenv("REFERENCE_DATE", "")
    evaluate_agent.STOP.clear()
    evaluate_agent.evaluate()
    assert first.read_text() == before
    assert json.loads(rerun.read_text()) == {"7": new_result}


# When the quota runs out, evaluation keeps finished cases and starts no new ones.
def test_evaluation_stops_on_quota_and_keeps_results(tmp_path, monkeypatch):
    started = []

    def fake_handle_ticket(order_id, message, server_file, label):
        started.append(label)
        if len(started) == 2:
            raise ConnectionError("quota reached")
        return {"decision": "approve", "reason": "ok", "policy_ref": "RET-001.2", "ticket_id": 1}

    monkeypatch.setattr(agent, "handle_ticket", fake_handle_ticket)
    monkeypatch.setattr(evaluate_agent, "RESULTS_FILE", tmp_path / "results.json")
    monkeypatch.setattr(evaluate_agent.shutil, "copytree", lambda *paths: None)  # not needed here
    monkeypatch.setattr(evaluate_agent.shutil, "copy", lambda *paths: None)
    monkeypatch.setattr("sys.argv", ["evaluate_agent.py"])
    monkeypatch.setenv("REFERENCE_DATE", "")  # evaluate() changes it; pytest restores it afterwards
    evaluate_agent.STOP.clear()
    evaluate_agent.evaluate()
    assert len(started) == 2
    assert list(json.loads((tmp_path / "results.json").read_text())) == ["1"]


# --out saves to the chosen file only, and the report shows the refunded amount.
def test_out_file_and_refunded_amount(tmp_path, monkeypatch, capsys):
    final = tmp_path / "final.json"
    result = {"decision": "approve", "reason": '{"refunded_sar":120.0}', "policy_ref": "RET-003.1"}
    monkeypatch.setattr(agent, "handle_ticket", lambda *arguments: result)
    monkeypatch.setattr(evaluate_agent, "RESULTS_FILE", tmp_path / "results.json")
    monkeypatch.setattr(evaluate_agent.shutil, "copytree", lambda *paths: None)
    monkeypatch.setattr(evaluate_agent.shutil, "copy", lambda *paths: None)
    monkeypatch.setattr("sys.argv", ["evaluate_agent.py", "--cases", "4", "--out", str(final)])
    monkeypatch.setenv("REFERENCE_DATE", "")
    evaluate_agent.STOP.clear()
    evaluate_agent.evaluate()
    assert json.loads(final.read_text()) == {"4": result}
    assert not (tmp_path / "results.json").exists()
    assert "case 4: approve, refunded 120.0 SAR" in capsys.readouterr().out
