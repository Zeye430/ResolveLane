"""The reason classifier: 13 reasons plus other; picked, then model, then keywords; safety and a
request for a person always act (DESIGN §2.3, Appendix A12.0)."""

import json
from pathlib import Path

import pytest

from resolvelane.orchestrator.classifier import (OTHER, REASONS, LLMReasonTier, ModelAnswer, ReasonClassifier,
                                                 from_v1_issues, keyword_signals, parse_model_answer)
from resolvelane.orchestrator.machine import load_reasons

LABELLED = [json.loads(line) for line in
            (Path(__file__).parent / "fixtures" / "reason_messages.jsonl").read_text().splitlines() if line.strip()]


def test_the_classifier_knows_the_13_reasons():
    assert sorted(REASONS) == sorted(load_reasons())


@pytest.mark.parametrize("case", LABELLED, ids=[case["text"][:40] for case in LABELLED])
def test_keywords_label_the_development_set(case):
    assert sorted(ReasonClassifier().classify(case["text"]).reasons) == sorted(case["reasons"])


def test_every_reason_has_development_examples():
    assert {reason for case in LABELLED for reason in case["reasons"]} == set(REASONS)


def test_nothing_recognised_is_other_with_two_guesses():
    classification = ReasonClassifier().classify("Hello")
    assert (classification.reasons, classification.primary, classification.labels) == ((), OTHER, (OTHER,))


def test_the_picked_reason_comes_first_but_safety_still_acts():
    classification = ReasonClassifier(model=lambda text, history: pytest.fail("no model call")).classify(
        "the fries were missing and now I have hives", picked="missing_items")
    assert classification.reasons == ("missing_items", "allergy_safety")
    assert classification.source == "picked"
    with pytest.raises(ValueError):
        ReasonClassifier().classify("hi", picked="refund_me")


def test_the_model_tier_answers_before_keywords_and_a_person_is_always_honoured():
    model = lambda text, history: ModelAnswer(("wrong_items",), ("wrong_items", "missing_items"), 0.1)
    classification = ReasonClassifier(model).classify("missing my order, get me a real person")
    assert classification.reasons == ("wrong_items", "human_request")
    assert (classification.source, classification.top_two) == ("model", ("wrong_items", "missing_items"))


def test_a_failing_model_tier_falls_back_to_keywords():
    def broken(text, history):
        raise TimeoutError
    assert ReasonClassifier(broken).classify("I want to cancel").reasons == ("cancellation",)


def test_v1_recognition_stands_in_for_the_model_in_a_turn():
    assert from_v1_issues(["missing_item", "late_delivery"]).reasons == ("missing_items", "late")
    assert from_v1_issues(["unknown"]) is None


def test_keyword_signals():
    assert keyword_signals("I'm having an allergic reaction").safety
    assert keyword_signals("let me talk to a person").human
    assert keyword_signals("where is my order") == keyword_signals("hello")


def test_model_answers_are_checked():
    answer = parse_model_answer('Sure: {"reasons": ["late", "made_up"], "top_two": ["late"], "safety": 0.2}')
    assert (answer.reasons, answer.top_two, answer.safety_score) == (("late",), ("late",), 0.2)
    for bad in ("no json", '{"safety": 0.1}', '{"reasons": [], "safety": 2}', '{"reasons": [], "safety": true}'):
        with pytest.raises(ValueError):
            parse_model_answer(bad)


def test_the_model_tier_through_llm_sim():
    """llm-sim answers the classifier's prompt with the keyword rules, deterministically and for free."""
    import anthropic
    from fastapi.testclient import TestClient

    from resolvelane.simulator import llm_sim

    client = anthropic.Anthropic(api_key="llm-sim", base_url="http://testserver",
                                 http_client=TestClient(llm_sim.create_service()))
    tier = LLMReasonTier(client, "llm-sim-1")
    for case in LABELLED:
        answer = tier(case["text"])
        assert sorted(answer.reasons) == sorted(case["reasons"]), case["text"]
