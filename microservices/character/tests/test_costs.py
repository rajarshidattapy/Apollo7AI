from orpheus_character.costs import summarize_costs


def test_missing_cost_remains_unknown() -> None:
    summary = summarize_costs(
        [
            {"cost_usd": 0.12, "cost_status": "estimated_from_usage"},
            {"cost_usd": None, "cost_status": "unknown"},
        ]
    )
    assert summary["openai_estimated_usd"] == 0.12
    assert summary["unknown_cost_events"] == 1
    assert summary["openai_cost_status"] == "partial_unknown"
