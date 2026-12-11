"""Deterministic premium calculator tool (B4).

Routes clear premium-math questions through exact table arithmetic instead of
letting the LLM invent numbers. Returns ``None`` when the question is not a
supported calculator case so normal RAG can continue.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from shieldbot.rewrite import get_chat_llm

ProductKind = Literal["motor", "health", "travel", "none"]


# --- Tables copied from the 2026 premium markdown (source of truth for maths) ---

MOTOR_COMPREHENSIVE_RATES: dict[str, list[float | None]] = {
    # bands: <=5M, 5-10M, 10-20M, >20M
    "private_car": [0.0300, 0.0275, 0.0250, 0.0225],
    "suv": [0.0325, 0.0300, 0.0275, 0.0250],
    "van": [0.0350, 0.0325, 0.0300, None],
    "motorcycle": [0.0400, 0.0350, None, None],
    "three_wheeler": [0.0450, None, None, None],
}

MOTOR_MIN_PREMIUM = {
    "private_car": 25_000,
    "suv": 25_000,
    "van": 25_000,
    "motorcycle": 8_000,
    "three_wheeler": 8_000,
}

MOTOR_THIRD_PARTY = {
    "private_car": 2_850,
    "suv": 2_850,
    "van": 3_400,
    "three_wheeler": 2_100,
    "motorcycle": 1_250,
}

HEALTH_PREMIUMS: dict[str, dict[str, int]] = {
    "18-30": {"silver": 28_000, "gold": 46_000, "platinum": 82_000},
    "31-40": {"silver": 34_000, "gold": 55_000, "platinum": 98_000},
    "41-50": {"silver": 45_000, "gold": 72_000, "platinum": 125_000},
    "51-60": {"silver": 62_000, "gold": 98_000, "platinum": 168_000},
    "61-65": {"silver": 85_000, "gold": 135_000, "platinum": 230_000},
    "child": {"silver": 15_000, "gold": 24_000, "platinum": 42_000},
}

TRAVEL_PREMIUMS: dict[str, dict[str, int]] = {
    # trip_band -> region -> LKR
    "1-7": {"asia": 4_800, "worldwide_ex_us": 7_500, "worldwide_inc_us": 11_000},
    "8-15": {"asia": 7_200, "worldwide_ex_us": 11_800, "worldwide_inc_us": 17_500},
    "16-30": {"asia": 11_500, "worldwide_ex_us": 18_900, "worldwide_inc_us": 27_800},
    "31-60": {"asia": 19_800, "worldwide_ex_us": 32_000, "worldwide_inc_us": 46_500},
    "61-90": {"asia": 26_500, "worldwide_ex_us": 43_500, "worldwide_inc_us": 63_000},
    "annual": {"asia": 38_000, "worldwide_ex_us": 62_000, "worldwide_inc_us": 89_000},
}

# Destinations that need Worldwide (excl. USA/Canada) rather than Asia
_NON_ASIA_HINTS = (
    "japan",
    "europe",
    "uk",
    "australia",
    "new zealand",
    "africa",
    "middle east",
    "dubai",
    "france",
    "germany",
    "italy",
)


class PremiumIntent(BaseModel):
    """Structured extraction for premium calculator routing."""

    product: ProductKind = Field(
        description="motor, health, travel, or none if not a premium calculation question"
    )
    cover_type: str | None = Field(
        default=None,
        description="For motor: comprehensive or third_party. Else null.",
    )
    vehicle_type: str | None = Field(
        default=None,
        description="private_car, suv, van, motorcycle, three_wheeler",
    )
    vehicle_value_lkr: float | None = None
    age: int | None = None
    health_plan: str | None = Field(
        default=None, description="silver, gold, or platinum"
    )
    trip_days: int | None = None
    destination: str | None = None
    region: str | None = Field(
        default=None,
        description="asia, worldwide_ex_us, worldwide_inc_us, or null to infer",
    )
    is_premium_question: bool = Field(
        description="True only when the user wants an exact premium amount computed"
    )


def _motor_band_index(value: float) -> int:
    if value <= 5_000_000:
        return 0
    if value <= 10_000_000:
        return 1
    if value <= 20_000_000:
        return 2
    return 3


def _health_age_band(age: int) -> str:
    if age < 18:
        return "child"
    if age <= 30:
        return "18-30"
    if age <= 40:
        return "31-40"
    if age <= 50:
        return "41-50"
    if age <= 60:
        return "51-60"
    if age <= 65:
        return "61-65"
    raise ValueError("Health Shield Plus standard bands end at age 65 in the table.")


def _travel_trip_band(days: int) -> str:
    if days <= 7:
        return "1-7"
    if days <= 15:
        return "8-15"
    if days <= 30:
        return "16-30"
    if days <= 60:
        return "31-60"
    if days <= 90:
        return "61-90"
    raise ValueError("Trip longer than 90 days — use annual multi-trip or contact an agent.")


def _infer_travel_region(destination: str | None, region: str | None) -> tuple[str, str]:
    if region in {"asia", "worldwide_ex_us", "worldwide_inc_us"}:
        label = {
            "asia": "Asia",
            "worldwide_ex_us": "Worldwide (excl. USA/Canada)",
            "worldwide_inc_us": "Worldwide (incl. USA/Canada)",
        }[region]
        return region, label

    dest = (destination or "").lower()
    if "usa" in dest or "united states" in dest or "canada" in dest:
        return "worldwide_inc_us", "Worldwide (incl. USA/Canada)"
    if any(hint in dest for hint in _NON_ASIA_HINTS):
        return (
            "worldwide_ex_us",
            "Worldwide (excl. USA/Canada) — destination is outside the Asia plan",
        )
    return "asia", "Asia"


def _format_lkr(amount: float) -> str:
    return f"LKR {amount:,.0f}"


def calculate_motor(intent: PremiumIntent) -> str | None:
    cover = (intent.cover_type or "comprehensive").lower().replace(" ", "_")
    vehicle = (intent.vehicle_type or "private_car").lower().replace(" ", "_")
    if vehicle in {"car", "private"}:
        vehicle = "private_car"
    if vehicle in {"jeep"}:
        vehicle = "suv"

    if cover in {"third_party", "third-party", "tp"}:
        if vehicle not in MOTOR_THIRD_PARTY:
            return None
        premium = MOTOR_THIRD_PARTY[vehicle]
        return (
            f"MotorShield Third Party annual premium for **{vehicle.replace('_', ' ')}** "
            f"is **{_format_lkr(premium)}** (fixed rate, 2026 table).\n\n"
            f"**Sources:** Calculated from Motor Premium Rates 2026 — Third Party table"
        )

    value = intent.vehicle_value_lkr
    if value is None or vehicle not in MOTOR_COMPREHENSIVE_RATES:
        return None

    band = _motor_band_index(value)
    rate = MOTOR_COMPREHENSIVE_RATES[vehicle][band]
    if rate is None:
        return (
            f"MotorShield Comprehensive is not offered for "
            f"**{vehicle.replace('_', ' ')}** in that value band (2026 table)."
        )

    raw = value * rate
    minimum = MOTOR_MIN_PREMIUM[vehicle]
    premium = max(raw, minimum)
    return (
        f"MotorShield Comprehensive premium for a **{vehicle.replace('_', ' ')}** "
        f"valued at {_format_lkr(value)}:\n\n"
        f"- Rate band: {rate:.2%} of agreed value\n"
        f"- Calculation: {rate:.2%} × {_format_lkr(value)} = {_format_lkr(raw)}\n"
        f"- Annual premium (before NCB and taxes): **{_format_lkr(premium)}**"
        + (
            f" (minimum premium {_format_lkr(minimum)} applied)"
            if premium > raw
            else ""
        )
        + "\n\n**Sources:** Calculated from Motor Premium Rates 2026 — Comprehensive table"
    )


def calculate_health(intent: PremiumIntent) -> str | None:
    if intent.age is None or not intent.health_plan:
        return None
    plan = intent.health_plan.lower().strip()
    if plan not in {"silver", "gold", "platinum"}:
        return None
    try:
        band = _health_age_band(intent.age)
    except ValueError as error:
        return str(error)

    premium = HEALTH_PREMIUMS[band][plan]
    return (
        f"Health Shield Plus **{plan.title()}** annual premium at age **{intent.age}** "
        f"(band {band}): **{_format_lkr(premium)}** per person (2026 table).\n\n"
        f"**Sources:** Calculated from Health Shield Plus Premium Table 2026"
    )


def calculate_travel(intent: PremiumIntent) -> str | None:
    if intent.trip_days is None:
        return None
    try:
        band = _travel_trip_band(intent.trip_days)
    except ValueError as error:
        return str(error)

    region_key, region_label = _infer_travel_region(intent.destination, intent.region)
    premium = TRAVEL_PREMIUMS[band][region_key]
    dest = intent.destination or "the selected region"
    return (
        f"Travel Guard for **{dest}**, **{intent.trip_days} days** "
        f"(band {band}):\n\n"
        f"- Plan: **{region_label}**\n"
        f"- Premium per traveller: **{_format_lkr(premium)}** (2026 table)\n\n"
        f"**Sources:** Calculated from Travel Guard Premium Table 2026 "
        f"(and Travel Guard policy destination rules where applicable)"
    )


def _looks_like_premium_question(question: str) -> bool:
    q = question.lower()
    return bool(
        re.search(
            r"\b(premium|how much|cost|price|rate|lkr|valued at|annual)\b",
            q,
        )
        and re.search(
            r"\b(motor|car|health|gold|silver|platinum|travel|trip|comprehensive|"
            r"third party|insurance)\b",
            q,
        )
    )


def extract_premium_intent(question: str) -> PremiumIntent | None:
    """Use the LLM to parse calculator fields; skip clearly unrelated questions."""
    if not _looks_like_premium_question(question):
        return None

    extractor = get_chat_llm().with_structured_output(PremiumIntent)
    intent = extractor.invoke(
        "Extract premium-calculation fields for Ceylon Shield from this question. "
        "Set product=none and is_premium_question=false if the user is not asking "
        "for an exact premium amount that can be computed from the rate tables.\n\n"
        f"Question: {question}"
    )
    if isinstance(intent, dict):
        intent = PremiumIntent.model_validate(intent)
    if not intent.is_premium_question or intent.product == "none":
        return None
    return intent


def try_premium_answer(question: str) -> str | None:
    """Return a deterministic premium answer, or ``None`` to fall through to RAG."""
    intent = extract_premium_intent(question)
    if intent is None:
        return None

    calculators: dict[str, Any] = {
        "motor": calculate_motor,
        "health": calculate_health,
        "travel": calculate_travel,
    }
    calculator = calculators.get(intent.product)
    if calculator is None:
        return None
    try:
        return calculator(intent)
    except Exception:
        return None
