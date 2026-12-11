"""Tests for the token-constrained provider prompt variant."""

from src.ai.prompts import build_messages


def test_compact_contract_includes_required_circuit_spec_fields():
    messages = build_messages("LED circuit", include_examples=False, compact_contract=True)
    assert len(messages) == 2
    contract = messages[0]["content"]
    for required_field in ('"name"', '"components"', '"nets"', '"board"', '"constraints"'):
        assert required_field in contract
