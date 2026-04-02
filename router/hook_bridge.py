#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from interaction import build_help_message, build_recommendation_message, parse_router_command
from router_service import analyze_task, deep_merge, load_router_config


@dataclass
class HookState:
    active_model: str = "sonnet-4.6"
    last_recommended_model: str = "sonnet-4.6"
    enabled: bool = True
    mode_override: str = ""
    last_summary: str = ""
    last_updated_at: str = ""


def _router_state_path(project_dir: str) -> Path:
    return Path(project_dir) / ".claude" / "router-state.json"


def _router_log_path(project_dir: str) -> Path:
    return Path(project_dir) / ".claude" / "router-decisions.jsonl"


def _ensure_dot_claude(project_dir: str) -> None:
    Path(project_dir, ".claude").mkdir(parents=True, exist_ok=True)


def _load_state(project_dir: str) -> HookState:
    path = _router_state_path(project_dir)
    if not path.exists():
        return HookState()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return HookState(
            active_model=str(payload.get("active_model", "sonnet-4.6")),
            last_recommended_model=str(payload.get("last_recommended_model", "sonnet-4.6")),
            enabled=bool(payload.get("enabled", True)),
            mode_override=str(payload.get("mode_override", "")),
            last_summary=str(payload.get("last_summary", "")),
            last_updated_at=str(payload.get("last_updated_at", "")),
        )
    except Exception:
        return HookState()


def _save_state(project_dir: str, state: HookState) -> None:
    _ensure_dot_claude(project_dir)
    path = _router_state_path(project_dir)
    path.write_text(
        json.dumps(
            {
                "active_model": state.active_model,
                "last_recommended_model": state.last_recommended_model,
                "enabled": state.enabled,
                "mode_override": state.mode_override,
                "last_summary": state.last_summary,
                "last_updated_at": state.last_updated_at,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _append_log(project_dir: str, event: Dict[str, Any]) -> None:
    _ensure_dot_claude(project_dir)
    line = json.dumps(event, ensure_ascii=False)
    with _router_log_path(project_dir).open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _recommend_model_with_policy_tweak(label: str, decision_model: str, risk_tags: list[str]) -> str:
    # User preference: Sonnet 4.6 for daily work; only recommend Opus on clear high-risk/complex tasks.
    high_risk = bool(risk_tags)
    if high_risk:
        return "opus"
    if label == "complex" and decision_model == "opus":
        return "opus"
    # For uncertain/medium without high-risk tags, bias toward Sonnet 4.6.
    return "sonnet-4.6"


def _recommend_model(
    label: str,
    decision_model: str,
    risk_tags: list[str],
    prefer_sonnet_for_uncertain: bool,
) -> str:
    if prefer_sonnet_for_uncertain:
        return _recommend_model_with_policy_tweak(label, decision_model, risk_tags)
    return decision_model


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_project_dir(input_data: Dict[str, Any]) -> str:
    return str(input_data.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())


def handle_user_prompt_submit(input_data: Dict[str, Any]) -> Dict[str, Any]:
    user_prompt = str(input_data.get("user_prompt", "")).strip()
    project_dir = _safe_project_dir(input_data)
    state = _load_state(project_dir)

    if not user_prompt:
        return {}

    command = parse_router_command(user_prompt)
    if command.command == "help":
        return {"systemMessage": build_help_message()}

    if command.command == "status":
        return {
            "systemMessage": (
                "Model Router status:\n"
                f"- enabled: {state.enabled}\n"
                f"- active_model: {state.active_model}\n"
                f"- last_recommended: {state.last_recommended_model}\n"
                f"- mode_override: {state.mode_override or 'none'}\n"
                f"- last_summary: {state.last_summary or 'n/a'}"
            )
        }

    if command.command == "why":
        return {"systemMessage": f"Last routing summary: {state.last_summary or 'n/a'}"}

    if command.command == "toggle" and command.value in {"on", "off"}:
        state.enabled = command.value == "on"
        state.last_updated_at = _now_iso()
        _save_state(project_dir, state)
        return {"systemMessage": f"Router is now {'enabled' if state.enabled else 'disabled'}."}

    if command.command == "mode" and command.value in {"rule", "haiku"}:
        state.mode_override = command.value
        state.last_updated_at = _now_iso()
        _save_state(project_dir, state)
        return {"systemMessage": f"Router mode override set to `{command.value}`."}

    if command.command == "switch" and command.value:
        state.active_model = command.value
        state.last_updated_at = _now_iso()
        _save_state(project_dir, state)
        _append_log(
            project_dir,
            {
                "ts": state.last_updated_at,
                "type": "confirmation",
                "selected_model": command.value,
                "session_id": input_data.get("session_id"),
            },
        )
        return {
            "continue": False,
            "suppressOutput": True,
            "systemMessage": (
                f"Router confirmed: target model set to {command.value}. "
                f"Run `/model {command.value}` now to apply in this session."
            ),
        }

    if command.command == "keep":
        _append_log(
            project_dir,
            {
                "ts": _now_iso(),
                "type": "confirmation",
                "selected_model": state.active_model,
                "session_id": input_data.get("session_id"),
                "note": "keep-current",
            },
        )
        return {"systemMessage": f"Router: keeping current target model `{state.active_model}`."}

    if not state.enabled:
        return {}

    config_path = Path(project_dir) / "router" / "config.example.yaml"
    config = load_router_config(config_path=config_path if config_path.exists() else "router/config.example.yaml")
    # Hook flow defaults to fast deterministic rules to avoid per-prompt overhead.
    hook_cfg = config.get("hook", {})
    min_prompt_chars = int(hook_cfg.get("min_prompt_chars", 12))
    if len(user_prompt) < min_prompt_chars:
        return {}

    mode_override = state.mode_override or str(hook_cfg.get("mode_override", "")).strip().lower()
    if mode_override in {"rule", "haiku"}:
        config = deep_merge(config, {"mode": mode_override})
    elif not str(config.get("mode", "rule")).strip():
        config = deep_merge(config, {"mode": "rule"})

    analysis = analyze_task(task=user_prompt, config=config)
    recommended = _recommend_model(
        label=analysis.classification.label,
        decision_model=analysis.decision.model,
        risk_tags=analysis.classification.risk_tags,
        prefer_sonnet_for_uncertain=bool(hook_cfg.get("prefer_sonnet_for_uncertain", True)),
    )
    if (not bool(hook_cfg.get("recommend_on_every_prompt", True))) and recommended == state.active_model:
        return {}
    state.last_summary = (
        f"{analysis.classification.label}({analysis.classification.confidence:.2f}) -> {recommended}; "
        f"risk={','.join(analysis.classification.risk_tags) or 'none'}"
    )
    state.last_recommended_model = recommended
    state.last_updated_at = _now_iso()
    _save_state(project_dir, state)

    _append_log(
        project_dir,
        {
            "ts": state.last_updated_at,
            "type": "recommendation",
            "session_id": input_data.get("session_id"),
            "prompt_preview": user_prompt[:160],
            "classification": analysis.classification.label,
            "confidence": analysis.classification.confidence,
            "risk_tags": analysis.classification.risk_tags,
            "recommended_model": recommended,
            "active_model": state.active_model,
        },
    )

    return {
        "systemMessage": build_recommendation_message(
            classification=analysis.classification,
            decision=analysis.decision,
            recommended_model=recommended,
        )
    }


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}", end="")
        return 0

    event_name = str(payload.get("hook_event_name", "")).strip()
    if event_name != "UserPromptSubmit":
        print("{}", end="")
        return 0

    try:
        output = handle_user_prompt_submit(payload)
    except Exception as exc:
        # Fail-open: never block user prompts if router hook fails.
        output = {
            "systemMessage": f"Model router hook failed open: {exc}",
        }
    print(json.dumps(output, ensure_ascii=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
