"""llm-sim: an Anthropic-compatible Messages endpoint that answers deterministically, for free.

    uvicorn --factory resolvelane.simulator.llm_sim:serve --port 8000
    ANTHROPIC_BASE_URL=http://llm-sim:8000 ANTHROPIC_API_KEY=llm-sim ANTHROPIC_MODEL=llm-sim-1

It recognizes the application's kinds of request by their system prompt:

- reason classification: the contact reasons the keyword rules find, in the classifier's JSON;
- issue recognition: the issues the keyword rules find in the latest message, confidence 0.9;
- a reply: the reference reply the rules wrote, as the JSON answer the reply agent expects;
- a summary: a fixed sentence.

Usage is reported as about one token per four characters, so metrics, traces and costs have
numbers to show. Nothing here calls a real model. Fault injection (429s, outages, slow answers)
for the gateway tests comes in P5.
"""

from __future__ import annotations

import json
import re
import uuid

from fastapi import FastAPI, Request

from resolvelane.assistant import detect_issues
from resolvelane.domain.case import Issue

_MESSAGE = re.compile(r"<message>\n(.*?)\n</message>", re.DOTALL)
_REFERENCE = re.compile(r"<reference_reply>\n(.*?)\n</reference_reply>", re.DOTALL)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))


def answer(system: str, prompt: str) -> str:
    if system.startswith("You sort customer messages"):
        from resolvelane.orchestrator.classifier import keyword_answer

        match = _MESSAGE.search(prompt)
        return json.dumps(keyword_answer(match.group(1) if match else prompt))
    if system.startswith("You classify customer messages"):
        match = _MESSAGE.search(prompt)
        issues = [issue.value for issue in detect_issues(match.group(1) if match else prompt)
                  if issue is not Issue.UNKNOWN]
        return json.dumps({"issues": issues, "confidence": 0.9})
    if (match := _REFERENCE.search(prompt)) is not None:
        return json.dumps({"reply": match.group(1), "sources": []})
    return "The customer and the assistant discussed the order; nothing is decided yet."


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def create_service() -> FastAPI:
    service = FastAPI(title="llm-sim")

    @service.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @service.post("/v1/messages")
    async def messages(request: Request) -> dict:
        body = await request.json()
        system = _text(body.get("system") or "")
        turns = body.get("messages") or []
        prompt = _text(turns[0].get("content", "")) if turns else ""
        text = answer(system, prompt)
        return {"id": f"msg_sim_{uuid.uuid4().hex[:16]}", "type": "message", "role": "assistant",
                "model": body.get("model", "llm-sim-1"), "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": _tokens(system + json.dumps(turns)), "output_tokens": _tokens(text)}}

    return service


def serve() -> FastAPI:
    """The service with this process's logging set up, for uvicorn --factory. A factory rather than
    a module-level app, so importing this module (the worker does, for the client) changes nothing."""
    from resolvelane.logs import configure_logging
    from resolvelane.settings import Settings

    configure_logging(Settings.from_env(service="llm-sim"))
    return create_service()

