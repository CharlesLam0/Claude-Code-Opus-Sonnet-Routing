from __future__ import annotations

from dataclasses import dataclass
from typing import List

from policies import RoutingDecision, TaskClassification


@dataclass
class RouterCommand:
    command: str
    value: str | None = None


def parse_router_command(user_prompt: str) -> RouterCommand:
    text = user_prompt.strip().lower()
    if text in {"/router", "/router help", "router help"}:
        return RouterCommand(command="help")
    if text in {"/router status", "router status"}:
        return RouterCommand(command="status")
    if text in {"/router keep", "router keep"}:
        return RouterCommand(command="keep")
    if text in {"/router on", "router on"}:
        return RouterCommand(command="toggle", value="on")
    if text in {"/router off", "router off"}:
        return RouterCommand(command="toggle", value="off")
    if text in {"/router mode rule", "router mode rule"}:
        return RouterCommand(command="mode", value="rule")
    if text in {"/router mode haiku", "router mode haiku"}:
        return RouterCommand(command="mode", value="haiku")
    if text in {"/router use opus", "router use opu", "router opus", "use opus"}:
        return RouterCommand(command="switch", value="opus")
    if text in {"/router use sonnet", "router sonnet", "use sonnet"}:
        return RouterCommand(command="switch", value="sonnet")
    if text in {"/router use sonnet-4.6", "use sonnet-4.6"}:
        return RouterCommand(command="switch", value="sonnet-4.6")
    if text in {"/router why", "router why"}:
        return RouterCommand(command="why")
    return RouterCommand(command="none")


def build_help_message() -> str:
    lines: List[str] = [
        "Model Router commands:",
        "- `/router status`",
        "- `/router help`",
        "- `/router on` / `/router off`",
        "- `/router mode rule` / `/router mode haiku`",
        "- `/router use sonnet` / `/router use opus` / `/router keep`",
        "- `/router why`",
    ]
    return "\n".join(lines)


def build_recommendation_message(
    classification: TaskClassification,
    decision: RoutingDecision,
    recommended_model: str,
) -> str:
    reasons = "; ".join(classification.reasons[:2]) if classification.reasons else "No specific reason."
    lines: List[str] = [
        f"Model Router suggestion: **{recommended_model}**",
        f"Classifier: {classification.label} (confidence={classification.confidence:.2f})",
        f"Reason: {decision.reason}",
        f"Signals: {reasons}",
        "Confirm switch only if you want it:",
        "- `/router use sonnet`",
        "- `/router use opus`",
        "- `/router keep`",
        "Router controls: `/router status` | `/router mode rule|haiku` | `/router off`",
        "Then run `/model <target>` to apply in this Claude Code session.",
    ]
    return "\n".join(lines)
