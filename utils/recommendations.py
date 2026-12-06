"""
Recommendation utilities
------------------------

Provides:
1. Government Authority recommendations
2. Public Traveller safety guidance

All recommendations are rule-based and derived from
historical accident characteristics.
"""


# ============================================================
# GOVERNMENT RECOMMENDATIONS
# ============================================================

def recommendations_for_selection(
    df,
    column,
    value,
    limit=8,
):
    """
    Generate recommendations for a selected city or accident cause.

    Parameters
    ----------
    df : pandas.DataFrame
        Filtered accident dataframe.

    column : str
        Usually 'city' or 'cause'.

    value : str
        Selected value.

    limit : int
        Maximum number of recommendations.

    Returns
    -------
    recommendations, subset, title
    """

    if df is None or df.empty:

        return (
            ["No historical accident records are available for this selection."],
            df,
            f"Recommendations for {value}",
        )


    if column not in df.columns:

        return (
            [f"No {column} information is available."],
            df,
            f"Recommendations for {value}",
        )


    subset = df[
        df[column].astype(str).str.lower()
        == str(value).lower()
    ].copy()


    if subset.empty:

        return (
            ["No historical accident records were found for this selection."],
            subset,
            f"Recommendations for {value}",
        )


    recommendations = []


    # --------------------------------------------------------
    # Dominant accident cause
    # --------------------------------------------------------

    if "cause" in subset.columns:

        cause_counts = (
            subset["cause"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        if not cause_counts.empty:

            cause = cause_counts.index[0]

            recommendations.append(
                f"Prioritise preventive measures around the dominant "
                f"recorded accident cause: {cause}."
            )


    # --------------------------------------------------------
    # Traffic density
    # --------------------------------------------------------

    if "traffic_density" in subset.columns:

        density_counts = (
            subset["traffic_density"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        if not density_counts.empty:

            density = density_counts.index[0]

            recommendations.append(
                f"Give additional monitoring attention to locations "
                f"where the historical traffic density is {density}."
            )


    # --------------------------------------------------------
    # Weather
    # --------------------------------------------------------

    if "weather" in subset.columns:

        weather_counts = (
            subset["weather"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        if not weather_counts.empty:

            weather = weather_counts.index[0]

            recommendations.append(
                f"Include weather-specific safety measures because "
                f"{weather} is the most frequently recorded weather "
                f"condition in this selection."
            )


    # --------------------------------------------------------
    # Visibility
    # --------------------------------------------------------

    if "visibility" in subset.columns:

        visibility_counts = (
            subset["visibility"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        if not visibility_counts.empty:

            visibility = visibility_counts.index[0]

            recommendations.append(
                f"Monitor visibility-related risk, particularly under "
                f"historically common visibility conditions such as "
                f"{visibility}."
            )


    # --------------------------------------------------------
    # Time period
    # --------------------------------------------------------

    if "time_period" in subset.columns:

        period_counts = (
            subset["time_period"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        if not period_counts.empty:

            period = period_counts.index[0]

            recommendations.append(
                f"Increase safety monitoring during the {period} "
                f"period because it has the highest historical "
                f"accident concentration."
            )


    # --------------------------------------------------------
    # Weekend / peak hour
    # --------------------------------------------------------

    if "is_peak_hour" in subset.columns:

        peak_values = subset["is_peak_hour"].astype(str).str.lower()

        peak_count = peak_values.isin(
            ["true", "1", "yes"]
        ).sum()

        if peak_count > 0:

            recommendations.append(
                "Strengthen monitoring and preventive measures during "
                "peak traffic hours."
            )


    # --------------------------------------------------------
    # Severity
    # --------------------------------------------------------

    if "accident_severity" in subset.columns:

        severity_counts = (
            subset["accident_severity"]
            .dropna()
            .astype(str)
            .str.lower()
            .value_counts()
        )

        if not severity_counts.empty:

            if "fatal" in severity_counts:

                recommendations.append(
                    "Prioritise locations associated with fatal "
                    "historical accidents for detailed safety review."
                )

            elif "major" in severity_counts:

                recommendations.append(
                    "Give priority to areas with major accident "
                    "records for preventive safety assessment."
                )


    # --------------------------------------------------------
    # Geographic concentration
    # --------------------------------------------------------

    if {
        "latitude",
        "longitude",
    }.issubset(subset.columns):

        coordinate_count = subset[
            ["latitude", "longitude"]
        ].dropna().shape[0]

        if coordinate_count > 0:

            recommendations.append(
                "Use the GIS accident concentration map to identify "
                "repeated accident locations and prioritise those "
                "areas for field inspection."
            )


    # --------------------------------------------------------
    # General recommendation
    # --------------------------------------------------------

    recommendations.append(
        "Continue monitoring historical accident trends and compare "
        "future records against this baseline to identify emerging "
        "risk areas."
    )


    # Remove duplicates while preserving order

    unique_recommendations = []

    for recommendation in recommendations:

        if recommendation not in unique_recommendations:

            unique_recommendations.append(recommendation)


    unique_recommendations = unique_recommendations[:limit]


    title = (
        f"Preventive Recommendations for "
        f"{value}"
    )


    return (
        unique_recommendations,
        subset,
        title,
    )


# ============================================================
# PUBLIC TRAVELLER SAFETY GUIDANCE
# ============================================================

def safety_guidance(
    weather=None,
    visibility=None,
    traffic_density=None,
    time_period=None,
    near_hotspot=False,
):
    """
    Generate simple traveller safety messages.
    """

    tips = []


    if near_hotspot:

        tips.append(
            "You are close to a historically recorded accident area. "
            "Reduce speed and remain alert."
        )


    if weather:

        weather_text = str(weather).lower()

        if any(
            word in weather_text
            for word in [
                "rain",
                "storm",
                "wet",
                "fog",
            ]
        ):

            tips.append(
                "Weather conditions may reduce visibility or road grip. "
                "Drive slowly and maintain extra following distance."
            )


    if visibility:

        visibility_text = str(visibility).lower()

        if any(
            word in visibility_text
            for word in [
                "poor",
                "low",
                "fog",
                "night",
            ]
        ):

            tips.append(
                "Visibility may be limited. Use appropriate lighting "
                "and increase your following distance."
            )


    if traffic_density:

        density_text = str(traffic_density).lower()

        if any(
            word in density_text
            for word in [
                "high",
                "heavy",
            ]
        ):

            tips.append(
                "Traffic density is historically high in this area. "
                "Avoid sudden lane changes and maintain a safe gap."
            )


    if time_period:

        period_text = str(time_period).lower()

        if period_text in [
            "night",
            "evening",
        ]:

            tips.append(
                "Extra caution is recommended during this time period."
            )


    if not tips:

        tips.append(
            "Follow speed limits, maintain a safe distance and stay "
            "alert to surrounding traffic."
        )


    return tips