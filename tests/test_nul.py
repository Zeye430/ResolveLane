"""U+0000: Postgres text and jsonb cannot hold it. Requests carrying it are refused before any work,
and model output is stored without it."""

import json

import anthropic
import pytest
from fastapi.testclient import TestClient

from resolvelane.access import TokenRegistry
from resolvelane.api import create_app
from resolvelane.llm import LLMProvider
from resolvelane.recognition import CascadeRecognizer, LLMTier, Rung
from resolvelane.reply_agent import ReplyAgent
from resolvelane.resilience import CircuitBreaker
from resolvelane.simulator import llm_sim
from resolvelane.simulator.fixtures import POLICIES
from resolvelane.store import CaseStore

# Invented tokens for fictional principals.
TOKENS = {"nul-test-token-customer-101-xxxx": {"subject_id": "demo-customer-101", "role": "customer"},
          "nul-test-token-agent-301-xxxxxxx": {"subject_id": "demo-agent-301", "role": "support_agent"}}
CUSTOMER, AGENT = ({"Authorization": f"Bearer {token}"} for token in TOKENS)


def llm_sim_provider() -> LLMProvider:
    client = anthropic.Anthropic(api_key="llm-sim", base_url="http://testserver",
                                 http_client=TestClient(llm_sim.create_service()), max_retries=0)
    return LLMProvider(client, "llm-sim-1", CircuitBreaker("llm-sim-nul-test", 3, 30), "llm-sim")


class CountingRecognizer:
    calls = 0

    def recognize(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("a refused request must not reach recognition")


def test_a_chat_message_with_nul_is_refused_before_any_model_call():
    recognizer = CountingRecognizer()
    client = TestClient(create_app(TokenRegistry(TOKENS), case_store=CaseStore(), recognizer=recognizer))
    response = client.post("/api/v1/chat", json={"message": "hi\u0000there", "order_id": "demo-order-1001"},
                           headers=CUSTOMER)
    assert response.status_code == 422
    assert recognizer.calls == 0


@pytest.mark.parametrize("path, body", [
    ("/api/v1/support/cases/{case}/messages", {"text": "hello\u0000"}),
    ("/api/v1/support/cases/{case}/resolution", {"note": "done\u0000"}),
    ("/api/v1/support/cases/{case}/refunds",
     {"items": [{"item_id": "item-1", "quantity": 1}], "reason": "missing\u0000"}),
])
def test_support_agent_text_with_nul_is_refused(path, body):
    client = TestClient(create_app(TokenRegistry(TOKENS), case_store=CaseStore()))
    case = client.post("/api/v1/chat", json={"message": "One of my wraps is missing",
                                             "order_id": "demo-order-1001"}, headers=CUSTOMER).json()["case_id"]
    response = client.post(path.format(case=case), json=body, headers=AGENT)
    assert response.status_code == 422, response.text


def test_nul_in_model_output_is_stripped_before_it_is_stored(monkeypatch):
    real = llm_sim.answer

    def with_nul(system, prompt):
        answer = real(system, prompt)
        if answer.startswith('{"reply"'):
            reply = json.loads(answer)
            return json.dumps({**reply, "reply": reply["reply"] + "\u0000"})  # the escape, inside the JSON
        return answer + "\u0000"  # a raw NUL in the text

    monkeypatch.setattr(llm_sim, "answer", with_nul)
    llm = llm_sim_provider()
    store = CaseStore()
    client = TestClient(create_app(TokenRegistry(TOKENS), case_store=store,
                                   recognizer=CascadeRecognizer([Rung(LLMTier(llm.client, llm.model))]),
                                   reply_agent=ReplyAgent(llm, POLICIES)))
    response = client.post("/api/v1/chat", json={"message": "One of my wraps is missing",
                                                 "order_id": "demo-order-1001"}, headers=CUSTOMER)
    assert response.status_code == 200, response.text
    assert "\u0000" not in response.json()["reply"]
    stored = store.get(response.json()["case_id"]).messages[1]
    assert stored.trace.written_by == "agent" and "\u0000" not in stored.text


def test_every_request_schema_refuses_nul_in_its_text():
    from pydantic import BaseModel, ValidationError

    from resolvelane import schemas

    requests = [model for name, model in vars(schemas).items()
                if name.endswith("Request") and isinstance(model, type) and issubclass(model, BaseModel)]
    assert len(requests) >= 8
    for model in requests:
        for field, info in model.model_fields.items():
            if info.annotation not in (str, str | None):
                continue
            with pytest.raises(ValidationError, match="NUL"):
                model.model_validate({name: (f.default if not f.is_required() else _valid(f)) for name, f in
                                      model.model_fields.items()} | {field: "a\u0000b"})


def _valid(field):
    return {str: "text", int: 1, bool: False}.get(field.annotation, [])


@pytest.mark.parametrize("path, headers", [
    ("/api/v1/cases/case-a%00b", CUSTOMER),
    ("/api/v1/support/cases/case-a%00b", AGENT),
])
def test_an_id_with_nul_in_the_path_is_not_found(path, headers):
    client = TestClient(create_app(TokenRegistry(TOKENS), case_store=CaseStore()))
    assert client.get(path, headers=headers).status_code == 404


def test_approving_a_refund_id_with_nul_is_not_found():
    client = TestClient(create_app(TokenRegistry(TOKENS), case_store=CaseStore()))
    assert client.post("/api/v1/support/refunds/r%00/approval", json={"version": 1}, headers=AGENT).status_code == 404
