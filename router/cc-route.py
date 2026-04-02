#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from providers import ClaudeProvider
from router_service import analyze_task, deep_merge, load_router_config


def _read_task(args: argparse.Namespace) -> str:
    if args.task:
        return args.task.strip()
    from_stdin = sys.stdin.read().strip()
    if from_stdin:
        return from_stdin
    raise RuntimeError("No task prompt provided. Use --task or pipe text to stdin.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Route tasks to Sonnet or Opus for Claude Code.")
    parser.add_argument("--task", help="Task prompt to route. If omitted, reads from stdin.")
    parser.add_argument("--config", default="router/config.example.yaml", help="Path to YAML/JSON config.")
    parser.add_argument("--mode", choices=["rule", "haiku"], help="Override classifier mode.")
    parser.add_argument("--default-model", help="Override default model (usually sonnet).")
    parser.add_argument("--escalation-model", help="Override escalation model (usually opus).")
    parser.add_argument("--haiku-model", help="Override haiku classifier model alias.")
    parser.add_argument("--binary", help="Claude CLI binary path.")
    parser.add_argument("--dry-run", action="store_true", help="Only print decision; do not invoke Claude.")
    parser.add_argument("--explain", action="store_true", help="Print classifier and policy explanation.")
    return parser


def _collect_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if args.mode:
        overrides["mode"] = args.mode
    if args.default_model:
        overrides.setdefault("models", {})["default"] = args.default_model
    if args.escalation_model:
        overrides.setdefault("models", {})["escalation"] = args.escalation_model
    if args.haiku_model:
        overrides.setdefault("models", {})["haiku"] = args.haiku_model
    if args.binary:
        overrides.setdefault("provider", {})["binary"] = args.binary
    return overrides


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = load_router_config(config_path=args.config)
    overrides = _collect_overrides(args)
    if overrides:
        config = deep_merge(config, overrides)

    task = _read_task(args)
    provider = ClaudeProvider(
        binary=config["provider"]["binary"],
        timeout_seconds=int(config["provider"]["timeout_seconds"]),
    )
    analysis = analyze_task(task=task, config=config, provider=provider)
    classification = analysis.classification
    decision = analysis.decision

    if args.explain or args.dry_run:
        print(
            json.dumps(
                {
                    "classification": {
                        "label": classification.label,
                        "confidence": classification.confidence,
                        "risk_tags": classification.risk_tags,
                        "reasons": classification.reasons,
                    },
                    "decision": {
                        "model": decision.model,
                        "fallback_model": decision.fallback_model,
                        "should_escalate": decision.should_escalate,
                        "reason": decision.reason,
                        "policy_path": decision.policy_path,
                    },
                },
                indent=2,
            )
        )

    if args.dry_run:
        return 0

    result = provider.run_task(
        prompt=task,
        model=decision.model,
        fallback_model=decision.fallback_model,
        extra_args=list(config["provider"].get("extra_args", [])),
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.exit_code != 0:
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        return result.exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
