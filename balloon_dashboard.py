import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from math import radians, sin, cos, sqrt, atan2

st.set_page_config(page_title="Balloon Mission Dashboard", layout="wide")
st.title("Vigo Sat 1 - Mission Analytics Console")

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("sensordata.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df["timestamp_ist"] = df["timestamp"].dt.tz_convert("Asia/Kolkata")

df = df.sort_values("timestamp")
df.replace([-9999, -273, -1], np.nan, inplace=True)

df_original = df.copy()

df = df.dropna(subset=["lat", "lon", "alt"]).copy()
df = df[df["alt"] > 0]
df = df.reset_index(drop=True)

# =========================================================
# DISTANCE CALCULATION (HAVERSINE)
# =========================================================

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

segments = [0]

for i in range(1, len(df)):
    segments.append(
        haversine(
            df.loc[i-1, "lat"], df.loc[i-1, "lon"],
            df.loc[i, "lat"], df.loc[i, "lon"]
        )
    )

df["segment_km"] = segments
df["cumulative_km"] = df["segment_km"].cumsum()

total_ground_distance = df["cumulative_km"].iloc[-1]

launch_to_land_distance = haversine(
    df.iloc[0]["lat"], df.iloc[0]["lon"],
    df.iloc[-1]["lat"], df.iloc[-1]["lon"]
)

# =========================================================
# FLIGHT PHASES
# =========================================================

df["alt_diff"] = df["alt"].diff()
df["phase"] = np.where(df["alt_diff"] >= 0, "Ascent", "Descent")

burst_index = df["alt"].idxmax()
burst_point = df.loc[burst_index]
burst_time = burst_point["timestamp_ist"]

flight_duration = df.iloc[-1]["timestamp_ist"] - df.iloc[0]["timestamp_ist"]
ascent_duration = burst_time - df.iloc[0]["timestamp_ist"]
descent_duration = df.iloc[-1]["timestamp_ist"] - burst_time

# =========================================================
# MISSION SUMMARY
# =========================================================

st.header("Mission Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Launch Time (IST)", df.iloc[0]["timestamp_ist"].strftime("%H:%M:%S"))
col2.metric("Landing Time (IST)", df.iloc[-1]["timestamp_ist"].strftime("%H:%M:%S"))
col3.metric("Burst Time (IST)", burst_time.strftime("%H:%M:%S"))
col4.metric("Total Flight Duration", str(flight_duration))

col5, col6, col7 = st.columns(3)

col5.metric("Max Altitude (m)", round(df["alt"].max(), 2))
col6.metric("Cumulative Drift Distance (km)", round(total_ground_distance, 2))
col7.metric("Straight-line Displacement (km)", round(launch_to_land_distance, 2))

st.write("Ascent Duration:", ascent_duration)
st.write("Descent Duration:", descent_duration)

# =========================================================
# ALTITUDE vs TIME (Temperature as Color)
# =========================================================

st.header("Altitude vs Time (Temperature Colored)")

fig_alt_temp = px.scatter(
    df,
    x="timestamp_ist",
    y="alt",
    color="temp",
    color_continuous_scale="Turbo",
    title="Altitude vs Time (Temperature Gradient)"
)

st.plotly_chart(fig_alt_temp, use_container_width=True)

# =========================================================
# CUMULATIVE DISTANCE
# =========================================================

st.header("Cumulative Drift Distance Over Time")

fig_dist = px.area(
    df,
    x="timestamp_ist",
    y="cumulative_km"
)

st.plotly_chart(fig_dist, use_container_width=True)

# =========================================================
# VELOCITY DISTRIBUTION
# =========================================================

st.header("Vertical Velocity Distribution")

st.plotly_chart(
    px.histogram(df, x="vel_v", nbins=40),
    use_container_width=True
)

# =========================================================
# TEMPERATURE DISTRIBUTION
# =========================================================

st.header("Temperature Distribution by Phase")

st.plotly_chart(
    px.box(df, x="phase", y="temp"),
    use_container_width=True
)

# =========================================================
# DATA QUALITY
# =========================================================

st.header("Data Quality")

expected_rows = int(
    (df_original["timestamp_ist"].max() -
     df_original["timestamp_ist"].min()).total_seconds()
) + 1

actual_rows = len(df_original)

st.write("Expected Rows (1Hz):", expected_rows)
st.write("Actual Logged Rows:", actual_rows)
st.write("Missing Packets:", expected_rows - actual_rows)

st.bar_chart(df_original.isnull().sum())

# =========================================================
# ================== KEEP EXISTING MAPS BELOW =============
# =========================================================

st.header("2D Flight Path")

fig_map = px.line_mapbox(df, lat="lat", lon="lon", zoom=9)
fig_map.update_traces(line=dict(color="red", width=5))
fig_map.update_layout(mapbox_style="open-street-map")
st.plotly_chart(fig_map, use_container_width=True)

st.header("3D Space Trajectory")

df["alt_visual"] = df["alt"] * 20

fig_3d = go.Figure()

fig_3d.add_trace(go.Scatter3d(
    x=df["lon"],
    y=df["lat"],
    z=df["alt_visual"],
    mode="lines",
    line=dict(color="yellow", width=6)
))

st.plotly_chart(fig_3d, use_container_width=True)