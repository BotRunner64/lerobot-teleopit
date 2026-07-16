"""Bundled LinkerHand O6 calibration used by dataset conversion."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class HandCalibration:
    open_raw: tuple[float, ...]
    close_raw: tuple[float, ...]
    range_tolerance: float

    @classmethod
    def load(cls) -> HandCalibration:
        raw = files("lerobot_teleopit").joinpath("hand_calibration.json").read_bytes()
        try:
            document = json.loads(raw)
            opened = tuple(float(value) for value in document["open_raw"])
            closed = tuple(float(value) for value in document["close_raw"])
            tolerance = float(document["range_tolerance"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid bundled hand calibration: {exc}") from exc
        if len(opened) != 6 or len(closed) != 6:
            raise ValueError("LinkerHand O6 calibration must contain six channels per hand")
        if not all(math.isfinite(value) for value in (*opened, *closed, tolerance)):
            raise ValueError("LinkerHand O6 calibration must contain only finite values")
        if any(
            open_value == close_value
            for open_value, close_value in zip(opened, closed, strict=True)
        ):
            raise ValueError("Each hand open/close calibration pair must span a non-zero range")
        if not 0.0 <= tolerance <= 0.01:
            raise ValueError("range_tolerance must be between 0 and 0.01")
        return cls(open_raw=opened, close_raw=closed, range_tolerance=tolerance)
