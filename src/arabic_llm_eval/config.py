"""Run configuration: dataclass + JSON file + environment overrides."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .errors import ConfigError
from .metrics import DEFAULT_METRICS, METRICS


@dataclass
class EvalConfig:
    model: str = "mock"
    suite: str = "builtin"
    metrics: List[str] = field(default_factory=lambda: list(DEFAULT_METRICS))
    batch_size: int = 16
    max_retries: int = 2
    timeout_s: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 42
    use_judge: bool = False
    judge_weight: float = 0.3
    failure_threshold: float = 0.5
    system_prompt: str = "أنت مساعد ذكي يجيب بالعربية بدقة واختصار."
    output_dir: str = "reports"

    def validate(self) -> "EvalConfig":
        unknown = [m for m in self.metrics if m not in METRICS and m != "mcq_accuracy"]
        if unknown:
            raise ConfigError(f"unknown metric(s): {', '.join(unknown)}")
        if self.batch_size <= 0:
            raise ConfigError("batch_size must be positive")
        if self.max_retries < 0:
            raise ConfigError("max_retries cannot be negative")
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigError("temperature must be within [0, 2]")
        if not 0.0 <= self.judge_weight <= 1.0:
            raise ConfigError("judge_weight must be within [0, 1]")
        if not 0.0 <= self.failure_threshold <= 1.0:
            raise ConfigError("failure_threshold must be within [0, 1]")
        if self.max_tokens <= 0:
            raise ConfigError("max_tokens must be positive")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"unknown config key(s): {', '.join(sorted(unknown))}")
        return cls(**known).validate()

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "EvalConfig":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"cannot read config {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError("config file must contain a JSON object")
        return cls.from_dict(data)

    @classmethod
    def from_env(cls, prefix: str = "ARABIC_EVAL_", base: Optional["EvalConfig"] = None) -> "EvalConfig":
        config = base or cls()
        data = config.to_dict()
        for key in list(data):
            raw = os.environ.get(prefix + key.upper())
            if raw is None:
                continue
            current = data[key]
            try:
                if isinstance(current, bool):
                    data[key] = raw.lower() in ("1", "true", "yes")
                elif isinstance(current, int):
                    data[key] = int(raw)
                elif isinstance(current, float):
                    data[key] = float(raw)
                elif isinstance(current, list):
                    data[key] = [item.strip() for item in raw.split(",") if item.strip()]
                else:
                    data[key] = raw
            except ValueError as exc:
                raise ConfigError(f"bad env value for {key}: {raw}") from exc
        return cls.from_dict(data)

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                          encoding="utf-8")
        return target
