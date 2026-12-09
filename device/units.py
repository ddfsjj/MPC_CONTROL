"""Field-confirmed engineering units, separate from the unmodified XLSX evidence."""
from __future__ import annotations

F4_TAG = "cdu_s7_flow_4"
F4_UNIT = "m³/h"
_F4_MAPPING = {
    "protocol": "s7", "device": "192.168.5.10", "db": 10,
    "offset": 172, "type": "real", "scale": 1.0,
}


def apply_field_units(tag: dict) -> dict:
    """Correct the reviewed F4 unit without rescaling its value or editing its source."""
    result = dict(tag)
    if tag["id"] != F4_TAG:
        return result
    for key, expected in _F4_MAPPING.items():
        if tag.get(key) != expected:
            raise ValueError(f"F4 {key} changed; review the field unit confirmation before use")
    if tag.get("unit") not in ("LPM", "m3/h", "m³/h"):
        raise ValueError("F4 source unit changed; review the field unit confirmation before use")
    result.update(
        source_unit=tag["unit"], unit=F4_UNIT,
        calibration="Raw F4 value is m3/h; field spot check 2026-11-18, scale remains 1",
        unit_confirmation={
            "date": "2026-11-18", "source": "operator field comparison",
            "indicator_value": 2.7, "indicator_unit": F4_UNIT, "rk_value": 2.7,
            "scope": "Unit and numeric scale spot check; protection thresholds remain separately commissioned",
        },
    )
    return result


def flow_to_m3h(value: float, unit: str) -> float:
    """Normalize a declared volumetric flow unit; never guess an unknown unit."""
    if unit in ("m³/h", "m3/h"):
        return float(value)
    if unit in ("LPM", "L/min"):
        return float(value) * 0.06
    raise ValueError(f"Unsupported flow unit: {unit!r}")
