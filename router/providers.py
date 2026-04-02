from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ProviderResult:
    stdout: str
    stderr: str
    exit_code: int
    command: List[str] = field(default_factory=list)


class ClaudeProvider:
    def __init__(self, binary: str = "claude", timeout_seconds: int = 180) -> None:
        self.binary = binary
        self.timeout_seconds = timeout_seconds

    def _ensure_binary(self) -> None:
        if shutil.which(self.binary) is None:
            raise RuntimeError(
                f"Claude binary '{self.binary}' not found in PATH. "
                "Install Claude Code CLI or set --binary."
            )

    def run_task(
        self,
        prompt: str,
        model: str,
        fallback_model: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
    ) -> ProviderResult:
        self._ensure_binary()
        cmd = [self.binary, "--print", "--model", model]
        if fallback_model:
            cmd.extend(["--fallback-model", fallback_model])
        if extra_args:
            cmd.extend(extra_args)
        cmd.append(prompt)
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        return ProviderResult(
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
            command=cmd,
        )

    def classify_with_haiku(self, task: str, haiku_model: str = "haiku") -> str:
        prompt = (
            "Classify this software task for model routing.\n"
            "Return only JSON with keys: label, confidence, risk_tags, reasons.\n"
            'label must be one of: "simple", "medium", "complex", "uncertain".\n'
            "confidence should be between 0 and 1.\n"
            "risk_tags should include any of: security, privacy, data-migration, "
            "production-incident, architecture, unknown-root-cause.\n\n"
            f"TASK:\n{task}\n"
        )
        result = self.run_task(prompt=prompt, model=haiku_model)
        if result.exit_code != 0:
            raise RuntimeError(
                f"Haiku classifier call failed (exit {result.exit_code}): {result.stderr.strip()}"
            )

        text = result.stdout.strip()
        # If model emits extra text, recover first JSON object.
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start : end + 1]

        # Validate JSON here so caller gets consistent error messages.
        json.loads(text)
        return text
