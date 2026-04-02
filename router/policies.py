from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Set


@dataclass
class TaskClassification:
    label: str
    confidence: float
    risk_tags: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


@dataclass
class RouterPolicy:
    quality_first: bool = True
    force_opus_tags: Set[str] = field(
        default_factory=lambda: {
            "security",
            "privacy",
            "data-migration",
            "production-incident",
            "architecture",
            "unknown-root-cause",
        }
    )
    prefer_sonnet_labels: Set[str] = field(default_factory=lambda: {"simple", "medium"})
    uncertainty_threshold: float = 0.55
    default_model: str = "sonnet"
    escalation_model: str = "opus"


@dataclass
class RoutingDecision:
    model: str
    fallback_model: str | None
    should_escalate: bool
    reason: str
    policy_path: List[str] = field(default_factory=list)


def _contains_force_tags(tags: Iterable[str], policy: RouterPolicy) -> bool:
    tag_set = set(tags)
    return bool(tag_set.intersection(policy.force_opus_tags))


def decide_route(classification: TaskClassification, policy: RouterPolicy) -> RoutingDecision:
    path: List[str] = []
    labels_for_sonnet = policy.prefer_sonnet_labels
    forced = _contains_force_tags(classification.risk_tags, policy)

    if forced:
        path.append("force-opus:high-risk-tag")
        return RoutingDecision(
            model=policy.escalation_model,
            fallback_model=policy.default_model,
            should_escalate=True,
            reason="High-risk task category requires strongest model.",
            policy_path=path,
        )

    if classification.label == "uncertain":
        path.append("uncertain-label")
        return RoutingDecision(
            model=policy.escalation_model,
            fallback_model=policy.default_model,
            should_escalate=True,
            reason="Classifier returned uncertain; quality-first escalates to Opus.",
            policy_path=path,
        )

    if classification.confidence < policy.uncertainty_threshold:
        path.append("low-confidence")
        return RoutingDecision(
            model=policy.escalation_model,
            fallback_model=policy.default_model,
            should_escalate=True,
            reason="Classification confidence below threshold; escalate to Opus.",
            policy_path=path,
        )

    if classification.label in labels_for_sonnet:
        path.append(f"prefer-sonnet:{classification.label}")
        return RoutingDecision(
            model=policy.default_model,
            fallback_model=policy.escalation_model if policy.quality_first else None,
            should_escalate=False,
            reason=f"Task classified as {classification.label}, suitable for Sonnet.",
            policy_path=path,
        )

    path.append("complex-default")
    return RoutingDecision(
        model=policy.escalation_model,
        fallback_model=policy.default_model,
        should_escalate=True,
        reason="Task classified as complex; route to Opus.",
        policy_path=path,
    )
