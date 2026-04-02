from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from classifier import classify_with_haiku, classify_with_rules, detect_planning_intent
from policies import RouterPolicy, RoutingDecision, TaskClassification, decide_route
from providers import ClaudeProvider


DEFAULT_CONFIG: Dict[str, Any] = {
    "mode": "rule",
    "strategy": "sonnet-first",
    "models": {
        "default": "sonnet",
        "escalation": "opus",
        "haiku": "haiku",
    },
    "policy": {
        "quality_first": True,
        "uncertainty_threshold": 0.55,
    },
    "provider": {
        "binary": "claude",
        "timeout_seconds": 180,
        "extra_args": [],
    },
    "hook": {
        "enabled": True,
        "min_prompt_chars": 12,
        "recommend_on_every_prompt": True,
        "prefer_sonnet_for_uncertain": True,
        "mode_override": "",
    },
}


@dataclass
class RouteAnalysis:
    classification: TaskClassification
    decision: RoutingDecision


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _coerce_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        payload = value[1:-1].strip()
        if not payload:
            return []
        return [item.strip().strip("'\"") for item in payload.split(",")]
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip().strip("'\"")


def _next_non_empty(lines: List[Tuple[int, str]], start: int) -> Tuple[int, str] | None:
    idx = start
    while idx < len(lines):
        indent, body = lines[idx]
        if body and not body.startswith("#"):
            return indent, body
        idx += 1
    return None


def parse_simple_yaml(text: str) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    lines: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        stripped = raw_line.strip()
        if stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        lines.append((indent, stripped))

    index = 0
    while index < len(lines):
        indent, body = lines[index]
        if indent != 0:
            raise ValueError(f"Unexpected indentation at top level: {body}")
        if ":" not in body:
            raise ValueError(f"Expected key:value at top level: {body}")

        key, rest = body.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        if rest:
            data[key] = _coerce_scalar(rest)
            index += 1
            continue

        nested: Dict[str, Any] = {}
        index += 1
        while index < len(lines) and lines[index][0] > indent:
            child_indent, child_body = lines[index]
            if ":" not in child_body:
                raise ValueError(f"Expected nested key:value: {child_body}")
            child_key, child_rest = child_body.split(":", 1)
            child_key = child_key.strip()
            child_rest = child_rest.strip()
            if child_rest:
                nested[child_key] = _coerce_scalar(child_rest)
                index += 1
                continue

            probe = _next_non_empty(lines, index + 1)
            if probe is None or probe[0] <= child_indent:
                nested[child_key] = None
                index += 1
                continue

            grand: Dict[str, Any] = {}
            index += 1
            while index < len(lines) and lines[index][0] > child_indent:
                grand_indent, grand_body = lines[index]
                if ":" not in grand_body:
                    raise ValueError(f"Expected grandchild key:value: {grand_body}")
                grand_key, grand_rest = grand_body.split(":", 1)
                grand[grand_key.strip()] = _coerce_scalar(grand_rest.strip())
                if grand_indent <= child_indent:
                    break
                index += 1
            nested[child_key] = grand

        data[key] = nested

    return data


def load_yaml_or_json(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        return parse_simple_yaml(text)
    return yaml.safe_load(text) or {}


def load_router_config(
    config_path: str | Path = "router/config.example.yaml",
    overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    path = Path(config_path)
    if path.exists():
        config = deep_merge(config, load_yaml_or_json(path))
    if overrides:
        config = deep_merge(config, overrides)
    config = normalize_config(config)
    return config


def normalize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    strategy = str(config.get("strategy", "sonnet-first")).strip().lower()
    presets: Dict[str, Dict[str, Any]] = {
        "quality-first": {
            "policy": {"quality_first": True, "uncertainty_threshold": 0.55},
            "hook": {"prefer_sonnet_for_uncertain": False},
        },
        "balanced": {
            "policy": {"quality_first": True, "uncertainty_threshold": 0.48},
            "hook": {"prefer_sonnet_for_uncertain": True},
        },
        "sonnet-first": {
            "policy": {"quality_first": False, "uncertainty_threshold": 0.4},
            "hook": {"prefer_sonnet_for_uncertain": True},
        },
    }
    if strategy in presets:
        config = deep_merge(config, presets[strategy])
    return config


def _build_policy(config: Dict[str, Any]) -> RouterPolicy:
    return RouterPolicy(
        quality_first=bool(config["policy"]["quality_first"]),
        uncertainty_threshold=float(config["policy"]["uncertainty_threshold"]),
        default_model=config["models"]["default"],
        escalation_model=config["models"]["escalation"],
    )


def analyze_task(
    task: str,
    config: Dict[str, Any],
    provider: ClaudeProvider | None = None,
) -> RouteAnalysis:
    if provider is None:
        provider = ClaudeProvider(
            binary=config["provider"]["binary"],
            timeout_seconds=int(config["provider"]["timeout_seconds"]),
        )

    mode = str(config.get("mode", "rule")).strip().lower()
    if mode == "haiku":
        classification = classify_with_haiku(
            task=task,
            haiku_infer=lambda prompt: provider.classify_with_haiku(
                task=prompt,
                haiku_model=config["models"]["haiku"],
            ),
        )
    else:
        classification = classify_with_rules(task)

    decision = decide_route(classification, _build_policy(config))

    # Planning/design tasks: force Opus recommendation/decision even if the
    # classifier would otherwise consider Sonnet safe.
    force_planning = bool(config.get("hook", {}).get("force_opus_for_planning", True))
    if force_planning:
        matched, planning_tags, planning_reasons = detect_planning_intent(task)
        if matched:
            if "architecture" not in classification.risk_tags:
                classification.risk_tags.extend(planning_tags)
                classification.risk_tags = sorted(set(classification.risk_tags))
            classification.reasons.extend(planning_reasons[:3])

            policy = _build_policy(config)
            decision.model = policy.escalation_model
            decision.fallback_model = policy.default_model
            decision.should_escalate = True
            decision.reason = "Planning/design task detected; route to Opus."
            decision.policy_path = list(decision.policy_path) + ["planning-force-opus"]

    return RouteAnalysis(classification=classification, decision=decision)
