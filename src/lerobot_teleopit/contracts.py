"""Loading and hashing of checked-in contract specifications."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import Any


def _read_spec(filename: str, override: str | Path | None = None) -> tuple[dict[str, Any], str]:
    if override is None:
        raw = files("lerobot_teleopit.specs").joinpath(filename).read_bytes()
    else:
        raw = Path(override).read_bytes()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON specification {override or filename}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Specification {override or filename} must contain a JSON object")
    return value, sha256(raw).hexdigest()


@dataclass(frozen=True)
class ProtocolSpec:
    document: dict[str, Any]
    sha256: str

    @classmethod
    def load(cls, path: str | Path | None = None) -> ProtocolSpec:
        document, digest = _read_spec("teleopit_policy_v1.json", path)
        if document.get("protocol_version") != 1:
            raise ValueError("Only teleopit policy protocol_version=1 is supported")
        return cls(document=document, sha256=digest)

    @property
    def version(self) -> int:
        return int(self.document["protocol_version"])

    @property
    def limits(self) -> dict[str, int]:
        return {key: int(value) for key, value in self.document["limits"].items()}


@dataclass(frozen=True)
class ConversionSpec:
    document: dict[str, Any]
    sha256: str
    open_raw: tuple[float, ...]
    close_raw: tuple[float, ...]
    range_tolerance: float

    @classmethod
    def load(cls, path: str | Path | None = None) -> ConversionSpec:
        document, digest = _read_spec("teleopit_v3_linkerhand_o6.json", path)
        hand = document.get("hand")
        if not isinstance(hand, dict):
            raise ValueError("Conversion specification is missing the hand object")
        channels = hand.get("channels_per_hand")
        opened = tuple(float(value) for value in hand.get("open_raw", ()))
        closed = tuple(float(value) for value in hand.get("close_raw", ()))
        if channels != 6 or len(opened) != 6 or len(closed) != 6:
            raise ValueError("The v1 LinkerHand O6 conversion requires six channels per hand")
        if any(
            open_value == close_value
            for open_value, close_value in zip(opened, closed, strict=True)
        ):
            raise ValueError("Each hand open/close calibration pair must span a non-zero range")
        tolerance = float(hand.get("range_tolerance", 0.0))
        if not 0.0 <= tolerance <= 0.01:
            raise ValueError("hand.range_tolerance must be between 0 and 0.01")
        return cls(
            document=document,
            sha256=digest,
            open_raw=opened,
            close_raw=closed,
            range_tolerance=tolerance,
        )
