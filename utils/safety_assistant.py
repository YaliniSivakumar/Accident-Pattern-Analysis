"""
Safety Assistant
----------------

Data-driven proximity safety assistant.

The assistant uses the user's current GPS location and
historical accident coordinates.

Distance zones:

> 5 km  -> Normal
<= 5 km -> Caution
<= 2 km -> Warning
<= 1 km -> High Alert

The assistant also determines whether the user is:

- approaching
- moving away
- approximately stationary
"""

from __future__ import annotations

import pandas as pd

from utils.gis_utils import (
    nearest_accident_location,
)
from utils.preprocessing import risk_label
from utils.risk_analysis import dominant_value


# ============================================================
# PROXIMITY ZONES
# ============================================================

def proximity_zone(
    distance_km: float | None,
) -> int:

    if distance_km is None:
        return 0

    if pd.isna(distance_km):
        return 0

    if distance_km <= 1.0:
        return 1

    if distance_km <= 2.0:
        return 2

    if distance_km <= 5.0:
        return 5

    return 0


# ============================================================
# ZONE LABEL
# ============================================================

def zone_label(
    zone: int,
) -> str:

    if zone == 1:
        return "HIGH ALERT"

    if zone == 2:
        return "WARNING"

    if zone == 5:
        return "CAUTION"

    return "NORMAL"


# ============================================================
# DIRECTION
# ============================================================

def movement_direction(
    previous_distance: float | None,
    current_distance: float | None,
    threshold_km: float = 0.03,
) -> str:

    if (
        previous_distance is None
        or current_distance is None
    ):
        return "tracking"

    difference = (
        previous_distance
        - current_distance
    )

    if difference > threshold_km:
        return "approaching"

    if difference < -threshold_km:
        return "moving_away"

    return "steady"


# ============================================================
# VOICE MESSAGE
# ============================================================

def build_voice_message(
    distance_km: float,
    zone: int,
    direction: str,
) -> str:

    if zone == 1:

        if direction == "approaching":
            return (
                "Safety alert. You are approaching "
                "a historically recorded accident area "
                "within one kilometre. "
                "Please slow down and drive carefully."
            )

        return (
            "High safety alert. You are within "
            "one kilometre of a historically recorded "
            "accident area. Please slow down and "
            "stay alert."
        )

    if zone == 2:

        if direction == "approaching":
            return (
                "Attention. You are getting closer "
                "to a historically recorded accident "
                "area within two kilometres. "
                "Please drive safely."
            )

        return (
            "Warning. You are within two kilometres "
            "of a historically recorded accident area. "
            "Please reduce speed and stay alert."
        )

    if zone == 5:

        if direction == "approaching":
            return (
                "Safety reminder. You are approaching "
                "a historically recorded accident area "
                "within five kilometres. "
                "Please keep driving safely."
            )

        return (
            "Attention. A historically recorded "
            "accident area is within five kilometres. "
            "Please stay alert and drive safely."
        )

    return (
        "You are currently more than five kilometres "
        "from the nearest recorded accident location."
    )


# ============================================================
# DISPLAY MESSAGE
# ============================================================

def build_display_message(
    distance_km: float,
    zone: int,
    direction: str,
) -> str:

    distance_text = (
        f"{distance_km:.2f} km"
    )

    if zone == 1:

        return (
            f"🔴 **High Alert:** "
            f"You are approximately {distance_text} "
            f"from the nearest historical accident location."
        )

    if zone == 2:

        return (
            f"🟠 **Warning:** "
            f"You are approximately {distance_text} "
            f"from the nearest historical accident location."
        )

    if zone == 5:

        return (
            f"🟡 **Caution:** "
            f"You are approximately {distance_text} "
            f"from the nearest historical accident location."
        )

    return (
        f"🟢 **Normal:** "
        f"The nearest historical accident location "
        f"is approximately {distance_text} away."
    )


# ============================================================
# FULL PROXIMITY ANALYSIS
# ============================================================

def analyse_proximity(
    user_lat: float,
    user_lon: float,
    accidents: pd.DataFrame,
    previous_distance: float | None = None,
    previous_accident_id: str | None = None,
):

    nearest, distance = nearest_accident_location(
        user_lat,
        user_lon,
        accidents,
    )

    if nearest is None:
        return {
            "nearest_accident": None,
            "distance_km": None,
            "zone": 0,
            "direction": "tracking",
            "zone_label": "NO DATA",
            "display_message": (
                "No historical accident coordinates "
                "are available for proximity analysis."
            ),
            "voice_message": None,
            "accident_id": None,
        }

    accident_id = str(
        nearest.get(
            "accident_id",
            nearest.name,
        )
    )

    # If nearest accident changed, don't incorrectly
    # compare distance against a completely different point.
    comparable_previous = (
        previous_distance
        if (
            previous_accident_id
            == accident_id
        )
        else None
    )

    direction = movement_direction(
        comparable_previous,
        distance,
    )

    zone = proximity_zone(
        distance
    )

    return {
        "nearest_accident": nearest,
        "distance_km": float(distance),
        "zone": zone,
        "direction": direction,
        "zone_label": zone_label(zone),
        "display_message": build_display_message(
            distance,
            zone,
            direction,
        ),
        "voice_message": build_voice_message(
            distance,
            zone,
            direction,
        ),
        "accident_id": accident_id,
    }


# ============================================================
# OLD RULE-BASED QUESTION ASSISTANT
# Kept for compatibility with other project files.
# ============================================================

def answer_question(
    question: str,
    df: pd.DataFrame,
    area_name: str = "this area",
) -> str:

    if df.empty:
        return (
            f"No historical accident data is available "
            f"for {area_name}."
        )

    q = question.lower().strip()

    if (
        "risk" in q
        and ("what" in q or "how" in q)
    ):

        avg_risk = (
            df["risk_score"].mean()
            if "risk_score" in df.columns
            else None
        )

        level = (
            risk_label(avg_risk)
            if avg_risk is not None
            else "UNKNOWN"
        )

        return (
            f"Based on {len(df)} historical "
            f"accident records, {area_name} "
            f"has a historical risk level of "
            f"{level}"
            + (
                f" with an average risk score "
                f"of {avg_risk:.2f}."
                if avg_risk is not None
                else "."
            )
        )

    if (
        "cause" in q
        and (
            "dominant" in q
            or "what" in q
        )
    ):

        cause = dominant_value(
            df,
            "cause",
        )

        if cause:
            return (
                f"The dominant recorded accident "
                f"cause in {area_name} is "
                f"'{cause}'."
            )

        return (
            f"Cause data is not available "
            f"for {area_name}."
        )

    if (
        "when" in q
        or (
            "dangerous" in q
            and "time" in q
        )
        or "most dangerous" in q
    ):

        period = dominant_value(
            df,
            "time_period",
        )

        hour = dominant_value(
            df,
            "hour",
        )

        parts = []

        if period:
            parts.append(
                f"the {str(period).lower()} period"
            )

        if (
            hour is not None
            and not pd.isna(hour)
        ):
            parts.append(
                f"around {int(hour)}:00"
            )

        if parts:

            return (
                f"{area_name.capitalize()} "
                f"has historically recorded more "
                f"accidents during "
                + " / ".join(parts)
                + "."
            )

        return (
            f"Time-based accident data is "
            f"not available for {area_name}."
        )

    if "rain" in q:

        return (
            "During rain, reduce speed, "
            "maintain additional following "
            "distance and avoid sudden "
            "braking or lane changes."
        )

    if (
        "why" in q
        and (
            "dangerous" in q
            or "risk" in q
        )
    ):

        cause = dominant_value(
            df,
            "cause",
        )

        period = dominant_value(
            df,
            "time_period",
        )

        message = (
            f"Historical accident records show "
            f"{len(df)} recorded accident(s) "
            f"in {area_name}."
        )

        if cause:

            message += (
                f" The dominant recorded cause "
                f"is '{cause}'"
            )

            if period:

                message += (
                    f", particularly during the "
                    f"{str(period).lower()} period."
                )

            else:

                message += "."

        return message

    return (
        "I can answer questions about "
        "historical accident risk, dominant "
        "causes and dangerous time periods."
    )


# ============================================================
# COMPATIBILITY
# ============================================================

SUGGESTED_QUESTIONS = [
    "What is the risk in this area?",
    "What is the dominant accident cause?",
    "When is this area most dangerous?",
    "What should I do during rain?",
    "Why is this area considered high risk?",
]