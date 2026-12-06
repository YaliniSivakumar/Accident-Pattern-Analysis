"""
GIS utilities for Accident Pattern Analysis.

This file contains:
- accident cluster maps
- city maps
- route maps
- Haversine distance
- nearest accident calculation
- route exposure scoring
- OSRM routing
"""

import math

import folium
import pandas as pd
import requests

from folium.plugins import MarkerCluster


# ============================================================
# CONSTANTS
# ============================================================

INDIA_CENTER = (
    22.9734,
    78.6569,
)

OSRM_URLS = [
    "https://router.project-osrm.org/route/v1/driving",
    "https://routing.openstreetmap.de/routed-car/route/v1/driving",
]


# ============================================================
# BASIC DATA CLEANING
# ============================================================

def valid_coords(df):

    if df is None or df.empty:
        return pd.DataFrame()

    required = {
        "latitude",
        "longitude",
    }

    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = df.copy()

    out["latitude"] = pd.to_numeric(
        out["latitude"],
        errors="coerce",
    )

    out["longitude"] = pd.to_numeric(
        out["longitude"],
        errors="coerce",
    )

    out = out.dropna(
        subset=[
            "latitude",
            "longitude",
        ]
    )

    out = out[
        out["latitude"].between(-90, 90)
        & out["longitude"].between(-180, 180)
    ]

    return out


# ============================================================
# HAVERSINE DISTANCE
# ============================================================

def haversine_distance_km(
    lat1,
    lon1,
    lat2,
    lon2,
):

    radius = 6371.0

    lat1 = math.radians(float(lat1))
    lon1 = math.radians(float(lon1))

    lat2 = math.radians(float(lat2))
    lon2 = math.radians(float(lon2))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a),
    )

    return radius * c


# ============================================================
# BASE MAP
# ============================================================

def base_map(
    center=None,
    zoom_start=5,
):

    if center is None:
        center = INDIA_CENTER

    return folium.Map(
        location=[
            float(center[0]),
            float(center[1]),
        ],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )


# ============================================================
# CITY ACCIDENT CLUSTER MAP
# ============================================================

def accident_count_cluster_map(
    df,
    center=None,
    zoom_start=11,
    max_points=5000,
):

    pts = valid_coords(df)

    if center is None:

        if not pts.empty:

            center = (
                pts["latitude"].mean(),
                pts["longitude"].mean(),
            )

        else:

            center = INDIA_CENTER


    m = base_map(
        center=center,
        zoom_start=zoom_start,
    )


    if pts.empty:
        return m


    if len(pts) > max_points:

        pts = pts.sample(
            max_points,
            random_state=42,
        )


    cluster = MarkerCluster(
        name="Historical Accident Count"
    )

    cluster.add_to(m)


    for _, row in pts.iterrows():

        lat = float(row["latitude"])
        lon = float(row["longitude"])

        severity = str(
            row.get(
                "accident_severity",
                "Unknown",
            )
        )

        cause = str(
            row.get(
                "cause",
                "Unknown",
            )
        )

        city = str(
            row.get(
                "city",
                "Unknown",
            )
        )


        popup = f"""
        <div style="font-family:Arial;min-width:190px">

            <b>Historical Accident</b><br><br>

            <b>City:</b> {city}<br>

            <b>Severity:</b> {severity}<br>

            <b>Cause:</b> {cause}<br>

            <b>Latitude:</b> {lat:.5f}<br>

            <b>Longitude:</b> {lon:.5f}

        </div>
        """


        folium.CircleMarker(
            location=[
                lat,
                lon,
            ],
            radius=5,
            color="#dc2626",
            fill=True,
            fill_color="#ef4444",
            fill_opacity=0.65,
            weight=1,
            popup=folium.Popup(
                popup,
                max_width=280,
            ),
        ).add_to(cluster)


    folium.LayerControl().add_to(m)

    return m


# ============================================================
# COMPATIBILITY FUNCTION FOR GOVERNMENT PAGE
# ============================================================

def accident_location_map(
    df,
    max_points=1500,
):

    return accident_count_cluster_map(
        df,
        zoom_start=5,
        max_points=max_points,
    )


# ============================================================
# HEATMAP
# ============================================================

def heatmap(
    df,
):

    pts = valid_coords(df)

    if pts.empty:

        return base_map()


    from folium.plugins import HeatMap

    center = (
        pts["latitude"].mean(),
        pts["longitude"].mean(),
    )

    m = base_map(
        center=center,
        zoom_start=10,
    )

    heat_data = (
        pts[
            [
                "latitude",
                "longitude",
            ]
        ]
        .values
        .tolist()
    )

    HeatMap(
        heat_data,
        radius=14,
        blur=18,
        min_opacity=0.25,
    ).add_to(m)

    return m


# ============================================================
# SEVERITY MAP
# ============================================================

def severity_map(
    df,
    max_points=1500,
):

    return accident_location_map(
        df,
        max_points=max_points,
    )


# ============================================================
# FIND NEAREST ACCIDENT
# ============================================================

def nearest_accident_location(
    user_lat,
    user_lon,
    df,
):

    pts = valid_coords(df)

    if pts.empty:
        return None, None


    distances = pts.apply(
        lambda row: haversine_distance_km(
            user_lat,
            user_lon,
            row["latitude"],
            row["longitude"],
        ),
        axis=1,
    )


    index = distances.idxmin()

    return (
        pts.loc[index],
        float(distances.loc[index]),
    )


# ============================================================
# ROUTE MAP
# ============================================================

def route_map(
    center,
    start=None,
    destination=None,
    route_geometry=None,
    accident_points=None,
):

    m = base_map(
        center=center,
        zoom_start=13,
    )


    # --------------------------------------------------------
    # Accident markers
    # --------------------------------------------------------

    if accident_points is not None:

        pts = valid_coords(accident_points)

        if not pts.empty:

            cluster = MarkerCluster(
                name="Historical Accidents"
            )

            cluster.add_to(m)


            sample = pts

            if len(sample) > 1500:

                sample = sample.sample(
                    1500,
                    random_state=42,
                )


            for _, row in sample.iterrows():

                folium.CircleMarker(
                    location=[
                        float(row["latitude"]),
                        float(row["longitude"]),
                    ],
                    radius=4,
                    color="#ef4444",
                    fill=True,
                    fill_color="#ef4444",
                    fill_opacity=0.45,
                    weight=1,
                ).add_to(cluster)


    # --------------------------------------------------------
    # Route
    # --------------------------------------------------------

    if route_geometry:

        folium.PolyLine(
            locations=[
                [
                    float(point[1]),
                    float(point[0]),
                ]
                for point in route_geometry
            ],
            color="#2563eb",
            weight=7,
            opacity=0.85,
            tooltip="Selected lower historical-exposure route",
        ).add_to(m)


    # --------------------------------------------------------
    # Current location
    # --------------------------------------------------------

    if start is not None:

        folium.Marker(
            location=[
                float(start[0]),
                float(start[1]),
            ],
            popup="Current Location",
            tooltip="Current Location",
            icon=folium.Icon(
                color="blue",
                icon="location-arrow",
                prefix="fa",
            ),
        ).add_to(m)


    # --------------------------------------------------------
    # Destination
    # --------------------------------------------------------

    if destination is not None:

        folium.Marker(
            location=[
                float(destination[0]),
                float(destination[1]),
            ],
            popup="Destination",
            tooltip="Destination",
            icon=folium.Icon(
                color="green",
                icon="flag",
                prefix="fa",
            ),
        ).add_to(m)


    folium.LayerControl().add_to(m)

    return m


# ============================================================
# GET ROUTES FROM OSRM
# ============================================================

def get_route_alternatives(
    start_lat,
    start_lon,
    dest_lat,
    dest_lon,
):

    coordinates = (
        f"{start_lon},{start_lat};"
        f"{dest_lon},{dest_lat}"
    )

    params = {
        "alternatives": "true",
        "steps": "false",
        "geometries": "geojson",
        "overview": "full",
    }

    for osrm_url in OSRM_URLS:

        try:

            response = requests.get(
                f"{osrm_url}/{coordinates}",
                params=params,
                timeout=15,
            )

            response.raise_for_status()

            data = response.json()

            if data.get("code") == "Ok" and data.get("routes"):

                return data["routes"]

        except requests.RequestException:

            # Try the next public OSRM service when one is busy or unavailable.
            continue

    # Fallback: when public routing services are unavailable (no internet or service down),
    # provide multiple simple route alternatives so the UI can still show options and
    # select the safest route using historical-accident exposure.
    distance_km = haversine_distance_km(start_lat, start_lon, dest_lat, dest_lon)

    # Helper: compute destination point given start lat/lon, bearing (deg) and distance (km)
    def destination_point(lat, lon, bearing_deg, distance_km):
        R = 6371.0
        bearing = math.radians(bearing_deg)
        lat1 = math.radians(lat)
        lon1 = math.radians(lon)
        d = distance_km / R

        lat2 = math.asin(math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(bearing))
        lon2 = lon1 + math.atan2(
            math.sin(bearing) * math.sin(d) * math.cos(lat1),
            math.cos(d) - math.sin(lat1) * math.sin(lat2),
        )

        return (math.degrees(lat2), math.degrees(lon2))

    # Midpoint
    mid_lat = (start_lat + dest_lat) / 2.0
    mid_lon = (start_lon + dest_lon) / 2.0

    # Determine detour offset distance depending on route length (min 0.5 km, max 3 km)
    offset_km = max(0.5, min(3.0, distance_km * 0.15))

    # Compute two perpendicular detour waypoints (left/right) from midpoint using bearings
    # Calculate bearing from start to dest
    def bearing_between(a_lat, a_lon, b_lat, b_lon):
        lat1 = math.radians(a_lat)
        lat2 = math.radians(b_lat)
        dlon = math.radians(b_lon - a_lon)
        x = math.sin(dlon) * math.cos(lat2)
        y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0

    base_bearing = bearing_between(start_lat, start_lon, dest_lat, dest_lon)
    left_bearing = (base_bearing + 90) % 360
    right_bearing = (base_bearing - 90) % 360

    left_wp = destination_point(mid_lat, mid_lon, left_bearing, offset_km)
    right_wp = destination_point(mid_lat, mid_lon, right_bearing, offset_km)

    # Build three candidate routes: direct, via left_wp, via right_wp
    candidates = []

    def build_route(coords_list):
        # coords_list are (lat, lon) tuples
        # geometry coords must be [lon, lat]
        coords_geo = [[float(lon), float(lat)] for lat, lon in coords_list]
        total_dist = 0.0
        total_dur = 0.0
        # estimate distance/duration per segment
        for i in range(len(coords_list) - 1):
            a = coords_list[i]
            b = coords_list[i + 1]
            seg_km = haversine_distance_km(a[0], a[1], b[0], b[1])
            total_dist += seg_km
            # assume average speed 40-50 km/h depending on urban context; use 45 km/h
            total_dur += (seg_km / 45.0) * 3600.0
        return {
            "geometry": {"coordinates": coords_geo},
            "distance": float(total_dist * 1000.0),
            "duration": float(total_dur),
        }

    # direct
    candidates.append(build_route([(start_lat, start_lon), (dest_lat, dest_lon)]))
    # left detour
    candidates.append(build_route([(start_lat, start_lon), left_wp, (dest_lat, dest_lon)]))
    # right detour
    candidates.append(build_route([(start_lat, start_lon), right_wp, (dest_lat, dest_lon)]))

    return candidates


# ============================================================
# ROUTE ACCIDENT EXPOSURE
# ============================================================

def route_accident_exposure(
    route_geometry,
    accident_df,
    corridor_km=0.75,
):

    pts = valid_coords(accident_df)

    if pts.empty:
        return 0.0


    if not route_geometry:
        return float("inf")


    # Convert route points to
    # latitude / longitude

    route_points = [
        (
            float(point[1]),
            float(point[0]),
        )
        for point in route_geometry
    ]


    # Reduce computation

    if len(route_points) > 250:

        step = max(
            1,
            len(route_points) // 250,
        )

        route_points = route_points[
            ::step
        ]


    accident_coordinates = list(
        zip(
            pts["latitude"].astype(float),
            pts["longitude"].astype(float),
        )
    )


    exposure = 0.0


    for accident_lat, accident_lon in accident_coordinates:

        nearest = float("inf")


        for route_lat, route_lon in route_points:

            distance = haversine_distance_km(
                accident_lat,
                accident_lon,
                route_lat,
                route_lon,
            )

            if distance < nearest:
                nearest = distance


        if nearest <= corridor_km:

            # Closer accidents receive
            # larger penalty.

            exposure += (
                1.0 /
                (nearest + 0.10)
            )


    return float(exposure)


# ============================================================
# SELECT SAFEST ROUTE
# ============================================================

def select_safest_route(
    routes,
    accident_df,
):

    if not routes:

        return None


    scored_routes = []


    for route in routes:

        geometry = (
            route
            .get("geometry", {})
            .get("coordinates", [])
        )


        exposure = route_accident_exposure(
            geometry,
            accident_df,
        )


        distance_km = (
            float(
                route.get(
                    "distance",
                    0,
                )
            )
            / 1000
        )


        duration_min = (
            float(
                route.get(
                    "duration",
                    0,
                )
            )
            / 60
        )


        scored_routes.append(
            {
                "route": route,
                "exposure": exposure,
                "distance_km": distance_km,
                "duration_min": duration_min,
            }
        )


    # Lower historical accident exposure
    # is preferred.
    #
    # Distance is only used as a
    # secondary tie-breaker.

    scored_routes.sort(
        key=lambda item: (
            item["exposure"],
            item["distance_km"],
        )
    )


    return scored_routes[0]
