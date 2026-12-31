from __future__ import annotations

from typing import Any


def summarize_costs(events: list[dict[str, Any]]) -> dict[str, Any]:
    known = [event["cost_usd"] for event in events if event.get("cost_usd") is not None]
    unknown = sum(1 for event in events if event.get("cost_status") == "unknown")
    return {
        # Field names are part of the public API and the Delta schema.
        "openai_estimated_usd": round(sum(known), 8),
        "openai_cost_status": "partial_unknown" if unknown else "estimated_from_usage",
        "unknown_cost_events": unknown,
        "databricks_job_list_cost_usd": None,
        "databricks_cost_status": "pending_billing",
        "total_observed_usd": round(sum(known), 8),
        "currency": "USD",
    }
