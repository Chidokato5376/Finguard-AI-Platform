"""Cấu hình cửa sổ cho các mô-đun Rapid Fund Dispersion (rfd_*), đọc từ config/fa2_features.yaml.

Giá trị được đọc MỘT lần lúc nạp mô-đun; cửa sổ đi vào VERSION của từng mô-đun nên đổi cấu hình
là đổi định danh kho đặc trưng (scripts/build_scenarios.py sẽ tính lại, không dùng nhầm file cũ).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.data.scenarios.stream import HOUR, MAX_WINDOW

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "fa2_features.yaml"
ENV = "FINGUARD_FA2_CONFIG"
DEFAULTS = {"fan_in": 168, "fan_out": 168, "rapid_transfer": 168, "intermediary": 168}


@dataclass(frozen=True)
class RFDConfig:
    window_hours: dict[str, float]
    recent_hours: float = 24
    chain_depth_cap: int = 4

    def window(self, module: str) -> int:
        """Cửa sổ của mô-đun, tính bằng giây."""
        return int(round(self.window_hours[module] * HOUR))

    @property
    def recent(self) -> int:
        return int(round(self.recent_hours * HOUR))


def validate(cfg: RFDConfig) -> RFDConfig:
    for name, hours in cfg.window_hours.items():
        seconds = hours * HOUR
        if not 0 < seconds <= MAX_WINDOW:
            raise ValueError(f"rfd.window_hours.{name} = {hours} giờ, phải trong (0; {MAX_WINDOW // HOUR}].")
    if not 0 < cfg.recent_hours * HOUR <= MAX_WINDOW:
        raise ValueError(f"rfd.recent_hours = {cfg.recent_hours} ngoài khoảng cho phép.")
    if not 1 <= cfg.chain_depth_cap <= 8:
        raise ValueError("rfd.chain_depth_cap phải trong [1; 8].")
    return cfg


def load(path: str | Path | None = None) -> RFDConfig:
    import yaml

    path = Path(path or os.environ.get(ENV) or DEFAULT_PATH)
    raw = {}
    if path.exists():
        raw = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("rfd", {})
    windows = {**DEFAULTS, **(raw.get("window_hours") or {})}
    return validate(RFDConfig(window_hours={k: float(v) for k, v in windows.items()},
                              recent_hours=float(raw.get("recent_hours", 24)),
                              chain_depth_cap=int(raw.get("chain_depth_cap", 4))))


CONFIG = load()
