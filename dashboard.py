"""Indiana Forest Intelligence — Statewide Fragmentation & Disturbance Platform.

An executive, single-page geospatial analytics platform for Indiana forestry,
conservation, and land-use decision-making powered by Google Earth Engine,
USGS Annual NLCD (1985-2024), PyGuidos MSPA, PyLandStats, and Plotly.
"""

from datetime import datetime
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import pylandstats as pls
    HAS_PYLANDSTATS = True
except ImportError:
    HAS_PYLANDSTATS = False

try:
    import folium
    from folium.plugins import Draw
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

try:
    from streamlit_folium import st_folium
    HAS_ST_FOLIUM = True
except ImportError:
    HAS_ST_FOLIUM = False

try:
    import ee
    HAS_EE = True
except ImportError:
    HAS_EE = False

try:
    import geemap
    HAS_GEEMAP = True
except ImportError:
    HAS_GEEMAP = False

try:
    from pyguidos import mspa as pyguidos_mspa
    HAS_PYGUIDOS = True
except ImportError:
    HAS_PYGUIDOS = False

try:
    from config import projectName as _RAW_GEE_PROJECT
    DEFAULT_GEE_PROJECT = "" if _RAW_GEE_PROJECT in ("", "YOUR_GEE_PROJECT_ID") else _RAW_GEE_PROJECT
except Exception:
    DEFAULT_GEE_PROJECT = ""

# ---------------------------------------------------------------------------
# Page configuration & executive design system
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indiana Forest Intelligence",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 3rem;
        max-width: 1440px;
    }
    .header-card {
        padding: 1.25rem 1.6rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.24);
        background: linear-gradient(125deg, rgba(20, 83, 45, 0.22) 0%, rgba(15, 23, 42, 0.08) 65%, rgba(14, 116, 144, 0.10) 100%);
        margin-bottom: 1.2rem;
    }
    .header-eyebrow {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #16a34a;
        margin-bottom: 0.25rem;
    }
    .header-title {
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 0 0.3rem 0;
        line-height: 1.15;
    }
    .header-sub {
        font-size: 0.94rem;
        opacity: 0.86;
        margin: 0;
        max-width: 920px;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.75rem;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .pill-green { background: rgba(22,163,74,0.16); color: #16a34a; border: 1px solid rgba(22,163,74,0.35); }
    .pill-amber { background: rgba(217,119,6,0.16); color: #d97706; border: 1px solid rgba(217,119,6,0.35); }
    .pill-red   { background: rgba(220,38,38,0.16); color: #dc2626; border: 1px solid rgba(220,38,38,0.35); }
    .pill-slate { background: rgba(148,163,184,0.14); border: 1px solid rgba(148,163,184,0.30); }
    .sec-head {
        font-size: 1.22rem;
        font-weight: 750;
        letter-spacing: -0.015em;
        margin-top: 1.6rem;
        margin-bottom: 0.15rem;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    }
    .sec-sub {
        font-size: 0.87rem;
        opacity: 0.78;
        margin-bottom: 0.85rem;
    }
    .brief-box {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        border-left: 4px solid #16a34a;
        border-top: 1px solid rgba(148,163,184,0.2);
        border-right: 1px solid rgba(148,163,184,0.2);
        border-bottom: 1px solid rgba(148,163,184,0.2);
        background: rgba(22, 163, 74, 0.05);
        margin: 0.6rem 0 1rem 0;
        font-size: 0.93rem;
        line-height: 1.55;
    }
    .score-card {
        padding: 0.95rem 1.15rem;
        border-radius: 12px;
        border: 1px solid rgba(148,163,184,0.25);
        background: rgba(148,163,184,0.05);
        text-align: center;
    }
    .score-num {
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0.15rem 0;
    }
    [data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 11px;
        padding: 0.75rem 0.95rem;
        background: rgba(148, 163, 184, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Domain constants & Indiana forestry presets
# ---------------------------------------------------------------------------
NLCD_ASSET = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"

INDIANA_PRESETS = {
    "Custom Drawn Circle": None,
    "Hoosier National Forest (Deam Wilderness)": (39.0350, -86.3250, 4000.0),
    "Brown County State Park": (39.1520, -86.2280, 3500.0),
    "Morgan-Monroe State Forest": (39.3180, -86.4420, 3500.0),
    "Purdue / Tippecanoe Riparian Interface": (40.4259, -86.9081, 3000.0),
    "Indianapolis Urban-Forest Fringe (Eagle Creek)": (39.8550, -86.3020, 3000.0),
    "Perry County Southern Timber Mosaic": (38.0750, -86.6350, 4000.0),
}

INDIANA_OUTLINE_FALLBACK = [
    [41.76, -87.53], [41.76, -84.81], [39.10, -84.82], [38.78, -85.17],
    [38.28, -85.75], [37.99, -86.25], [37.78, -87.12], [37.90, -87.90],
    [38.13, -88.02], [38.74, -87.53], [39.35, -87.53], [41.76, -87.53],
]

FOREST_CODES = [41, 42, 43, 90]

NLCD_CLASSES = {
    11: "Open water",
    12: "Snow/ice",
    21: "Developed, open space",
    22: "Developed, low intensity",
    23: "Developed, medium intensity",
    24: "Developed, high intensity",
    31: "Barren",
    41: "Deciduous forest",
    42: "Evergreen forest",
    43: "Mixed forest",
    52: "Shrub/scrub",
    71: "Grassland/herbaceous",
    81: "Pasture/hay",
    82: "Cultivated crops",
    90: "Woody wetlands",
    95: "Emergent herbaceous wetlands",
}

NLCD_PALETTE = {
    "Open water": "#466b9f",
    "Snow/ice": "#d1def8",
    "Developed, open space": "#dec5c5",
    "Developed, low intensity": "#d99282",
    "Developed, medium intensity": "#eb0000",
    "Developed, high intensity": "#ab0000",
    "Barren": "#b3ac9f",
    "Deciduous forest": "#2e7d32",
    "Evergreen forest": "#1b5e20",
    "Mixed forest": "#66bb6a",
    "Shrub/scrub": "#ccb879",
    "Grassland/herbaceous": "#d4d4a8",
    "Pasture/hay": "#d4c838",
    "Cultivated crops": "#b06c2b",
    "Woody wetlands": "#5e9ec7",
    "Emergent herbaceous wetlands": "#3b7ea1",
}

LOSS_DRIVER_MAP = {
    52: "Forestry / Early Succession",
    71: "Forestry / Early Succession",
    81: "Agricultural Conversion",
    82: "Agricultural Conversion",
    21: "Urban & Infrastructure",
    22: "Urban & Infrastructure",
    23: "Urban & Infrastructure",
    24: "Urban & Infrastructure",
    31: "Urban & Infrastructure",
    11: "Hydrologic / Wetland Shift",
    95: "Hydrologic / Wetland Shift",
}

DRIVER_COLORS = {
    "Forestry / Early Succession": "#ca8a04",
    "Agricultural Conversion": "#ea580c",
    "Urban & Infrastructure": "#dc2626",
    "Hydrologic / Wetland Shift": "#0284c7",
    "Other": "#64748b",
}

MSPA_CLASSES = {
    "Core": [17, 117],
    "Edge": [3, 67, 35, 103, 167, 135],
    "Perforation": [5, 69, 37, 105, 169, 137],
    "Islet": [9, 109],
    "Branch": [1, 101],
    "Loop": [65, 165],
    "Bridge": [33, 133],
}

MSPA_COLORS = [
    "#eeeeee",  # Nonforest
    "#166534",  # Core
    "#f59e0b",  # Edge
    "#ec4899",  # Perforation
    "#8b5cf6",  # Islet
    "#a16207",  # Branch
    "#06b6d4",  # Loop
    "#2563eb",  # Bridge
]

PIPELINE_METRIC_NAMES = {
    "forest_pct": "Forest cover (%)",
    "forest_area_ha": "Forest area (ha)",
    "num_patches": "Number of patches",
    "mean_patch_area_ha": "Mean patch area (ha)",
    "largest_patch_index": "Largest patch index (%)",
    "edge_density_m_ha": "Edge density (m/ha)",
    "core_area_ha_d1": "Core area, 1-px edge (ha)",
    "core_area_ha_d2": "Core area, 2-px edge (ha)",
    "core_area_ha_d3": "Core area, 3-px edge (ha)",
    "core_pct_d1": "Core % of forest, 1-px edge",
    "core_pct_d2": "Core % of forest, 2-px edge",
    "core_pct_d3": "Core % of forest, 3-px edge",
}


# ---------------------------------------------------------------------------
# Utility & scoring helpers
# ---------------------------------------------------------------------------
def fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def zoom_for_radius(radius_m: float) -> int:
    """Pick a Leaflet zoom level that frames a circle of radius_m cleanly."""
    if radius_m <= 500:
        return 15
    if radius_m <= 1200:
        return 14
    if radius_m <= 2500:
        return 13
    if radius_m <= 5500:
        return 12
    if radius_m <= 12000:
        return 11
    if radius_m <= 25000:
        return 10
    if radius_m <= 50000:
        return 9
    return 8


def compute_integrity_score(stats: dict, ts_df: pd.DataFrame) -> tuple[int, str, str]:
    """Composite Forest Structural Integrity Score (0-100) from core share, persistence & loss."""
    core_pct = float(stats.get("core_pct_forest") or 0.0)
    forest_a = float(stats.get("forest_a_ha") or 0.0)
    loss_ha = float(stats.get("loss_ha") or 0.0)
    loss_rate = (loss_ha / forest_a * 100.0) if forest_a > 0 else 0.0

    # Long-term retention (start -> end of trend window)
    retention = 100.0
    if not ts_df.empty and ts_df.iloc[0]["forest_area_ha"] > 0:
        retention = min(100.0, ts_df.iloc[-1]["forest_area_ha"] / ts_df.iloc[0]["forest_area_ha"] * 100.0)

    # Weighted composite: 55% Core interior share + 25% Long-term retention + 20% Low recent loss
    loss_component = max(0.0, 100.0 - loss_rate * 8.0)
    raw = 0.55 * core_pct + 0.25 * retention + 0.20 * loss_component
    score = int(round(max(0.0, min(100.0, raw))))

    if score >= 70:
        return score, "High Structural Integrity", "#16a34a"
    if score >= 45:
        return score, "Moderate Fragmentation", "#d97706"
    return score, "High Fragmentation Risk", "#dc2626"


def build_executive_brief(stats: dict, ts_df: pd.DataFrame, dest_df: pd.DataFrame, y_disp: int, y_a: int, y_b: int, ed_m: int) -> str:
    """Generate a concise, data-grounded ecological management brief."""
    parts = []
    parts.append(
        f"In <b>{y_disp}</b>, forest covers <b>{stats['forest_pct']:.1f}%</b> "
        f"(<b>{stats['forest_disp_ha']:,.1f} ha</b>) of the selected Indiana study area, "
        f"of which <b>{stats['core_pct_forest']:.1f}%</b> (<b>{stats['core_disp_ha']:,.1f} ha</b>) "
        f"qualifies as interior core habitat beyond a {ed_m} m edge buffer."
    )
    if y_a != y_b:
        if stats["loss_ha"] > 0.01:
            top_driver = "mixed land-use transitions"
            if not dest_df.empty:
                d_grp = dest_df.groupby("driver")["area_ha"].sum().sort_values(ascending=False)
                top_driver = f"<b>{d_grp.index[0]}</b> ({d_grp.iloc[0]:.2f} ha)"
            parts.append(
                f"Between <b>{y_a} and {y_b}</b>, the region recorded <b>{stats['loss_ha']:,.2f} ha</b> "
                f"of gross canopy loss and <b>{stats['gain_ha']:,.2f} ha</b> of gain "
                f"(net <b>{stats['net_ha']:+,.2f} ha</b>), primarily associated with {top_driver}."
            )
        else:
            parts.append(
                f"Between <b>{y_a} and {y_b}</b>, canopy remained stable with negligible mapped forest loss "
                f"(net <b>{stats['net_ha']:+,.2f} ha</b>)."
            )
    if not ts_df.empty and len(ts_df) > 1:
        y0, y1 = int(ts_df.iloc[0]["year"]), int(ts_df.iloc[-1]["year"])
        delta_ha = ts_df.iloc[-1]["forest_area_ha"] - ts_df.iloc[0]["forest_area_ha"]
        worst_idx = ts_df["period_net_change_ha"].idxmin()
        worst_yr = int(ts_df.loc[worst_idx, "year"])
        worst_val = float(ts_df.loc[worst_idx, "period_net_change_ha"])
        spike_note = (
            f" Largest single-period contraction occurred in <b>{worst_yr}</b> ({worst_val:+,.1f} ha)."
            if worst_val < -0.5
            else ""
        )
        parts.append(
            f"Across the long-term record (<b>{y0}–{y1}</b>), net forest area shifted by "
            f"<b>{delta_ha:+,.1f} ha</b>.{spike_note}"
        )
    return " ".join(parts)


def build_html_briefing(
    lat: float, lon: float, radius_m: float, score: int, rating: str, brief_html: str,
    stats: dict, lc_df: pd.DataFrame, dest_df: pd.DataFrame, y_disp: int, y_a: int, y_b: int, ed_m: int
) -> str:
    """Export a clean, printable standalone HTML executive briefing."""
    lc_rows = "".join(
        f"<tr><td>{r.class_name}</td><td style='text-align:right'>{r.area_ha:,.2f}</td><td style='text-align:right'>{r.pct_circle:.1f}%</td></tr>"
        for r in lc_df.head(8).itertuples()
    )
    dest_rows = "".join(
        f"<tr><td>{r.class_name}</td><td>{r.driver}</td><td style='text-align:right'>{r.area_ha:,.2f}</td><td style='text-align:right'>{r.pct_of_loss:.1f}%</td></tr>"
        for r in dest_df.head(6).itertuples()
    ) if not dest_df.empty else "<tr><td colspan='4'>No mapped forest loss in this window.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Indiana Forest Intelligence Briefing</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:860px;margin:32px auto;color:#1e293b;line-height:1.55;padding:0 20px;}}
h1{{margin:0 0 4px 0;color:#14532d;}} .meta{{color:#64748b;font-size:13px;margin-bottom:20px;}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0;}}
.card{{border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;background:#f8fafc;}}
.lbl{{font-size:11px;text-transform:uppercase;color:#64748b;font-weight:700;}}
.val{{font-size:20px;font-weight:800;margin-top:4px;color:#0f172a;}}
.brief{{background:#f0fdf4;border-left:4px solid #16a34a;padding:14px 16px;border-radius:8px;margin:18px 0;}}
table{{width:100%;border-collapse:collapse;margin:12px 0 22px 0;font-size:13px;}}
th,td{{border-bottom:1px solid #e2e8f0;padding:8px 10px;text-align:left;}} th{{background:#f1f5f9;font-weight:700;}}
</style></head><body>
<h1>Indiana Forest Fragmentation Briefing</h1>
<div class="meta">Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} &middot; Region: ({lat:.5f}, {lon:.5f}), Radius {radius_m/1000:.2f} km &middot; Source: USGS Annual NLCD via Google Earth Engine</div>
<div class="grid">
  <div class="card"><div class="lbl">Integrity Score</div><div class="val">{score}/100 ({rating})</div></div>
  <div class="card"><div class="lbl">Forest Area ({y_disp})</div><div class="val">{stats['forest_disp_ha']:,.1f} ha ({stats['forest_pct']:.1f}%)</div></div>
  <div class="card"><div class="lbl">Core Interior ({ed_m}m)</div><div class="val">{stats['core_disp_ha']:,.1f} ha ({stats['core_pct_forest']:.1f}%)</div></div>
  <div class="card"><div class="lbl">Net Change ({y_a}-{y_b})</div><div class="val">{stats['net_ha']:+,.2f} ha</div></div>
</div>
<div class="brief">{brief_html}</div>
<h3>USGS NLCD Land-Cover Composition ({y_disp})</h3>
<table><thead><tr><th>Land-Cover Class</th><th style='text-align:right'>Area (ha)</th><th style='text-align:right'>Share</th></tr></thead><tbody>{lc_rows}</tbody></table>
<h3>Forest-Loss Destinations ({y_a} to {y_b})</h3>
<table><thead><tr><th>Destination Class</th><th>Management Driver</th><th style='text-align:right'>Area (ha)</th><th style='text-align:right'>Share of Loss</th></tr></thead><tbody>{dest_rows}</tbody></table>
</body></html>"""


# ---------------------------------------------------------------------------
# Google Earth Engine analytics engine
# ---------------------------------------------------------------------------
def _load_gee_service_account_from_secrets():
    """Return (service_account_dict, project_id) from st.secrets if configured, else (None, '')."""
    try:
        secrets = st.secrets
    except Exception:
        return None, ""

    sa_dict = None
    try:
        if "GEE_SERVICE_ACCOUNT_JSON" in secrets and str(secrets["GEE_SERVICE_ACCOUNT_JSON"]).strip():
            raw = secrets["GEE_SERVICE_ACCOUNT_JSON"]
            sa_dict = json.loads(raw) if isinstance(raw, str) else dict(raw)
        elif "gee_service_account" in secrets:
            sa_dict = dict(secrets["gee_service_account"])
    except Exception:
        sa_dict = None

    proj = ""
    try:
        if "GEE_PROJECT_ID" in secrets and str(secrets["GEE_PROJECT_ID"]).strip():
            proj = str(secrets["GEE_PROJECT_ID"]).strip()
    except Exception:
        pass
    if not proj and isinstance(sa_dict, dict):
        proj = str(sa_dict.get("project_id", "")).strip()

    return sa_dict, proj


@st.cache_resource
def init_gee(project_id: str):
    if not HAS_EE:
        return False, "`earthengine-api` is not installed."
    try:
        sa_dict, secret_proj = _load_gee_service_account_from_secrets()
        resolved_proj = (project_id or "").strip() or secret_proj
        if sa_dict and sa_dict.get("client_email"):
            creds = ee.ServiceAccountCredentials(
                sa_dict["client_email"],
                key_data=json.dumps(sa_dict),
            )
            if resolved_proj:
                ee.Initialize(credentials=creds, project=resolved_proj)
            else:
                ee.Initialize(credentials=creds)
            return True, "Connected (Cloud Service Account)"

        if resolved_proj:
            ee.Initialize(project=resolved_proj)
        else:
            ee.Initialize()
        return True, "Connected"
    except Exception as exc:
        return False, str(exc)


def _indiana_geom():
    return (
        ee.FeatureCollection("TIGER/2018/States")
        .filter(ee.Filter.eq("STATEFP", "18"))
        .geometry()
    )


def _ee_nlcd_year(year: int):
    return (
        ee.ImageCollection(NLCD_ASSET)
        .filter(ee.Filter.calendarRange(year, year, "year"))
        .mosaic()
        .select([0])
    )


def _ee_forest_and_valid(land_img):
    valid = land_img.neq(250).And(land_img.neq(0))
    forest = land_img.remap(FOREST_CODES, [1, 1, 1, 1], 0).updateMask(valid)
    return forest, valid


@st.cache_data(ttl=1800)
def get_indiana_boundary_geojson(project_id: str):
    ok, _ = init_gee(project_id)
    if not ok:
        return None
    return _indiana_geom().simplify(500).getInfo()


@st.cache_data(ttl=3600)
def get_available_nlcd_years(project_id: str) -> list[int]:
    """Query the latest available years directly from USGS Annual NLCD in GEE."""
    ok, _ = init_gee(project_id)
    if not ok:
        return list(range(1985, 2025))
    try:
        dates_ms = ee.ImageCollection(NLCD_ASSET).aggregate_array("system:time_start").getInfo()
        yrs = sorted({pd.Timestamp(ms, unit="ms").year for ms in dates_ms if ms is not None})
        return yrs if yrs else list(range(1985, 2025))
    except Exception:
        return list(range(1985, 2025))


@st.cache_data(ttl=1800)
def get_statewide_gee_tile_urls(
    project_id: str,
    display_year: int,
    year_from: int,
    year_to: int,
    edge_depth_px: int,
    clip_circle: bool,
    lat: float,
    lon: float,
    radius_m: float,
):
    ok, msg = init_gee(project_id)
    if not ok:
        raise RuntimeError(msg)

    indiana = _indiana_geom()
    geom = (
        ee.Geometry.Point([lon, lat]).buffer(radius_m).intersection(indiana, 1)
        if clip_circle
        else indiana
    )

    lc_disp = _ee_nlcd_year(display_year)
    forest_disp, _ = _ee_forest_and_valid(lc_disp)
    kernel = ee.Kernel.square(radius=edge_depth_px, units="pixels")
    core_disp = forest_disp.focal_min(kernel=kernel).And(forest_disp)
    edge_disp = forest_disp.And(core_disp.Not())
    frag_img = edge_disp.multiply(1).add(core_disp.multiply(2)).selfMask()

    lc_a = _ee_nlcd_year(year_from)
    lc_b = _ee_nlcd_year(year_to)
    forest_a, valid_a = _ee_forest_and_valid(lc_a)
    forest_b, valid_b = _ee_forest_and_valid(lc_b)
    comparable = valid_a.And(valid_b)
    loss_img = comparable.And(forest_a.eq(1)).And(forest_b.eq(0)).selfMask()
    gain_img = comparable.And(forest_a.eq(0)).And(forest_b.eq(1)).selfMask()

    return {
        "frag": frag_img.clip(geom).getMapId(
            {"min": 1, "max": 2, "palette": ["#f59e0b", "#166534"]}
        )["tile_fetcher"].url_format,
        "forest": forest_disp.selfMask().clip(geom).getMapId(
            {"min": 1, "max": 1, "palette": ["#228b22"]}
        )["tile_fetcher"].url_format,
        "loss": loss_img.clip(geom).getMapId(
            {"min": 1, "max": 1, "palette": ["#dc2626"]}
        )["tile_fetcher"].url_format,
        "gain": gain_img.clip(geom).getMapId(
            {"min": 1, "max": 1, "palette": ["#2563eb"]}
        )["tile_fetcher"].url_format,
    }


@st.cache_data(ttl=1800)
def compute_circle_analysis_gee(
    project_id: str,
    lat: float,
    lon: float,
    radius_m: float,
    display_year: int,
    year_from: int,
    year_to: int,
    edge_depth_px: int,
):
    ok, msg = init_gee(project_id)
    if not ok:
        raise RuntimeError(msg)

    circle = ee.Geometry.Point([lon, lat]).buffer(radius_m).intersection(_indiana_geom(), 1)
    in_state_area_ha = float(circle.area(1).divide(10000).getInfo())
    if in_state_area_ha <= 0.01:
        raise ValueError("Selected circle does not overlap Indiana. Draw a circle inside the state.")

    lc_disp = _ee_nlcd_year(display_year)
    forest_disp, valid_disp = _ee_forest_and_valid(lc_disp)
    kernel = ee.Kernel.square(radius=edge_depth_px, units="pixels")
    core_disp = forest_disp.focal_min(kernel=kernel).And(forest_disp)
    edge_disp = forest_disp.And(core_disp.Not())

    lc_a = _ee_nlcd_year(year_from)
    lc_b = _ee_nlcd_year(year_to)
    forest_a, valid_a = _ee_forest_and_valid(lc_a)
    forest_b, valid_b = _ee_forest_and_valid(lc_b)
    comparable = valid_a.And(valid_b)
    loss = comparable.And(forest_a.eq(1)).And(forest_b.eq(0))
    gain = comparable.And(forest_a.eq(0)).And(forest_b.eq(1))

    px_ha = ee.Image.pixelArea().divide(10000)
    area_stack = ee.Image.cat([
        px_ha.updateMask(valid_disp).rename("valid_ha"),
        px_ha.updateMask(forest_disp.eq(1)).rename("forest_disp_ha"),
        px_ha.updateMask(core_disp.eq(1)).rename("core_disp_ha"),
        px_ha.updateMask(edge_disp.eq(1)).rename("edge_disp_ha"),
        px_ha.updateMask(forest_a.eq(1)).rename("forest_a_ha"),
        px_ha.updateMask(forest_b.eq(1)).rename("forest_b_ha"),
        px_ha.updateMask(loss.eq(1)).rename("loss_ha"),
        px_ha.updateMask(gain.eq(1)).rename("gain_ha"),
    ])

    sums = area_stack.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=circle,
        scale=30,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo()

    valid_ha = float(sums.get("valid_ha") or 0.0)
    forest_disp_ha = float(sums.get("forest_disp_ha") or 0.0)
    core_disp_ha = float(sums.get("core_disp_ha") or 0.0)
    edge_disp_ha = float(sums.get("edge_disp_ha") or 0.0)
    forest_a_ha = float(sums.get("forest_a_ha") or 0.0)
    forest_b_ha = float(sums.get("forest_b_ha") or 0.0)
    loss_ha = float(sums.get("loss_ha") or 0.0)
    gain_ha = float(sums.get("gain_ha") or 0.0)

    # NLCD land-cover composition
    lc_hist_raw = lc_disp.updateMask(valid_disp).reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=circle,
        scale=30,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo()
    lc_hist = next(iter(lc_hist_raw.values()), {}) if lc_hist_raw else {}
    total_valid_px = sum(float(v) for v in (lc_hist or {}).values())
    lc_rows = []
    for code_str, px_cnt in (lc_hist or {}).items():
        code = int(float(code_str))
        if code in NLCD_CLASSES:
            cnt_f = float(px_cnt)
            lc_rows.append(
                {
                    "nlcd_code": code,
                    "class_name": NLCD_CLASSES[code],
                    "area_ha": round(cnt_f * 0.09, 2),
                    "pct_circle": round((cnt_f / total_valid_px * 100.0) if total_valid_px > 0 else 0.0, 2),
                }
            )
    lc_df = pd.DataFrame(
        lc_rows, columns=["nlcd_code", "class_name", "area_ha", "pct_circle"]
    ).sort_values("area_ha", ascending=False)

    # Patch count / mean / largest patch (up to 15 km radius)
    patch_count = None
    mean_patch_ha = None
    largest_patch_ha = None
    if radius_m <= 15000 and forest_disp_ha > 0:
        try:
            labels = forest_disp.selfMask().connectedComponents(
                connectedness=ee.Kernel.plus(1), maxSize=1024
            ).select("labels")
            hist = labels.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=circle,
                scale=30,
                maxPixels=1e8,
                bestEffort=True,
            ).getInfo().get("labels") or {}
            if hist:
                areas_ha = [float(cnt) * 0.09 for cnt in hist.values() if cnt > 0]
                if areas_ha:
                    patch_count = len(areas_ha)
                    mean_patch_ha = float(np.mean(areas_ha))
                    largest_patch_ha = float(np.max(areas_ha))
        except Exception:
            pass

    # What lost forest became + management driver classification
    dest_rows = []
    if year_from != year_to and loss_ha > 0:
        dest_hist_raw = lc_b.updateMask(loss.eq(1)).reduceRegion(
            reducer=ee.Reducer.frequencyHistogram(),
            geometry=circle,
            scale=30,
            maxPixels=1e9,
            bestEffort=True,
        ).getInfo()
        dest_hist = next(iter(dest_hist_raw.values()), {}) if dest_hist_raw else {}
        total_loss_px = sum(float(v) for v in (dest_hist or {}).values())
        for code_str, px_cnt in (dest_hist or {}).items():
            code = int(float(code_str))
            cnt_f = float(px_cnt)
            dest_rows.append(
                {
                    "nlcd_code": code,
                    "class_name": NLCD_CLASSES.get(code, f"Class {code}"),
                    "driver": LOSS_DRIVER_MAP.get(code, "Other"),
                    "pixels": int(round(cnt_f)),
                    "area_ha": round(cnt_f * 0.09, 3),
                    "pct_of_loss": round((cnt_f / total_loss_px * 100.0) if total_loss_px > 0 else 0.0, 1),
                }
            )
    dest_df = pd.DataFrame(
        dest_rows, columns=["nlcd_code", "class_name", "driver", "pixels", "area_ha", "pct_of_loss"]
    ).sort_values("area_ha", ascending=False)

    stats = {
        "in_state_area_ha": in_state_area_ha,
        "valid_ha": valid_ha,
        "forest_disp_ha": forest_disp_ha,
        "forest_pct": (forest_disp_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0,
        "core_disp_ha": core_disp_ha,
        "edge_disp_ha": edge_disp_ha,
        "core_pct_forest": (core_disp_ha / forest_disp_ha * 100.0) if forest_disp_ha > 0 else 0.0,
        "edge_pct_forest": (edge_disp_ha / forest_disp_ha * 100.0) if forest_disp_ha > 0 else 0.0,
        "forest_a_ha": forest_a_ha,
        "forest_b_ha": forest_b_ha,
        "loss_ha": loss_ha,
        "gain_ha": gain_ha,
        "net_ha": gain_ha - loss_ha,
        "patch_count": patch_count,
        "mean_patch_ha": mean_patch_ha,
        "largest_patch_ha": largest_patch_ha,
    }
    return stats, lc_df, dest_df


@st.cache_data(ttl=1800)
def compute_circle_timeseries_gee(
    project_id: str,
    lat: float,
    lon: float,
    radius_m: float,
    start_year: int,
    end_year: int,
    step: int,
    edge_depth_px: int,
):
    ok, msg = init_gee(project_id)
    if not ok:
        raise RuntimeError(msg)

    circle = ee.Geometry.Point([lon, lat]).buffer(radius_m).intersection(_indiana_geom(), 1)
    kernel = ee.Kernel.square(radius=edge_depth_px, units="pixels")
    px_ha = ee.Image.pixelArea().divide(10000)

    years = list(range(start_year, end_year + 1, step))
    if years[-1] != end_year:
        years.append(end_year)

    def per_year(y):
        y_num = ee.Number(y)
        lc = (
            ee.ImageCollection(NLCD_ASSET)
            .filter(ee.Filter.calendarRange(y_num, y_num, "year"))
            .mosaic()
            .select([0])
        )
        valid = lc.neq(250).And(lc.neq(0))
        forest = lc.remap(FOREST_CODES, [1, 1, 1, 1], 0).updateMask(valid)
        core = forest.focal_min(kernel=kernel).And(forest)
        edge = forest.And(core.Not())
        img = ee.Image.cat([
            px_ha.updateMask(valid).rename("valid_ha"),
            px_ha.updateMask(forest.eq(1)).rename("forest_ha"),
            px_ha.updateMask(core.eq(1)).rename("core_ha"),
            px_ha.updateMask(edge.eq(1)).rename("edge_ha"),
        ])
        res = img.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=circle,
            scale=30,
            maxPixels=1e9,
            bestEffort=True,
        )
        return ee.Feature(
            None,
            {
                "year": y_num,
                "valid_ha": res.get("valid_ha"),
                "forest_ha": res.get("forest_ha"),
                "core_ha": res.get("core_ha"),
                "edge_ha": res.get("edge_ha"),
            },
        )

    fc = ee.FeatureCollection(ee.List(years).map(per_year)).getInfo()
    rows = []
    for feat in fc.get("features", []):
        p = feat.get("properties", {})
        v_ha = float(p.get("valid_ha") or 0.0)
        f_ha = float(p.get("forest_ha") or 0.0)
        c_ha = float(p.get("core_ha") or 0.0)
        e_ha = float(p.get("edge_ha") or 0.0)
        rows.append(
            {
                "year": int(p["year"]),
                "forest_area_ha": round(f_ha, 2),
                "core_area_ha": round(c_ha, 2),
                "edge_area_ha": round(e_ha, 2),
                "forest_pct": round((f_ha / v_ha * 100.0) if v_ha > 0 else 0.0, 2),
                "core_pct_forest": round((c_ha / f_ha * 100.0) if f_ha > 0 else 0.0, 2),
                "edge_pct_forest": round((e_ha / f_ha * 100.0) if f_ha > 0 else 0.0, 2),
                "core_to_edge_ratio": round((c_ha / e_ha) if e_ha > 0 else np.nan, 3),
            }
        )
    df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    df["period_net_change_ha"] = df["forest_area_ha"].diff().fillna(0.0).round(2)
    return df


# ---------------------------------------------------------------------------
# PyLandStats + SciPy live landscape ecology engine
# ---------------------------------------------------------------------------
def _edge_length_meters(forest, nonforest, inside, res):
    rx, ry = res[0], res[1]
    f_in = forest & inside
    h = (f_in[:, :-1] & nonforest[:, 1:]).sum() + (nonforest[:, :-1] & f_in[:, 1:]).sum()
    v = (f_in[:-1, :] & nonforest[1:, :]).sum() + (nonforest[:-1, :] & f_in[1:, :]).sum()
    return float(h * ry + v * rx)


def _calculate_pipeline_metrics_single_year(full, inside, crop, res, connectivity: int):
    struct = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    cell_ha = res[0] * res[1] / 10_000.0
    forest = full == 1
    nonforest = full == 2
    nodata_mask = full == 0

    valid_in = inside & ~nodata_mask
    if not valid_in.any():
        raise RuntimeError("No valid NLCD cells inside selected circle.")

    landscape_ha = float(valid_in.sum() * cell_ha)
    forest_ha = float((forest & inside).sum() * cell_ha)

    out = {
        "landscape_area_ha": landscape_ha,
        "forest_area_ha": forest_ha,
        "forest_pct": forest_ha / landscape_ha * 100.0,
    }

    if forest_ha == 0:
        out["num_patches"] = 0
        out["mean_patch_area_ha"] = np.nan
        out["largest_patch_index"] = 0.0
        out["edge_density_m_ha"] = 0.0
        for d in (1, 2, 3):
            out[f"core_area_ha_d{d}"] = 0.0
            out[f"num_core_areas_d{d}"] = 0
            out[f"core_pct_d{d}"] = np.nan
        return out

    circle_only = np.where(inside, full, 0).astype(np.uint8)
    clipped = circle_only[crop]

    ls = pls.Landscape(clipped, res=res, nodata=0, neighborhood_rule=str(connectivity))
    n_patches = int(ls.number_of_patches(class_val=1))
    out["num_patches"] = n_patches
    out["mean_patch_area_ha"] = (forest_ha / n_patches) if n_patches > 0 else np.nan
    out["largest_patch_index"] = float(ls.largest_patch_index(class_val=1))

    edge_m = _edge_length_meters(forest, nonforest, inside, res)
    out["edge_density_m_ha"] = edge_m / landscape_ha

    for d in (1, 2, 3):
        shrunk = ndimage.binary_erosion(forest | nodata_mask, struct, iterations=d, border_value=1)
        core_in = shrunk & forest & inside
        core_ha = float(core_in.sum() * cell_ha)
        _, core_count = ndimage.label(core_in, struct)
        out[f"core_area_ha_d{d}"] = core_ha
        out[f"num_core_areas_d{d}"] = int(core_count)
        out[f"core_pct_d{d}"] = core_ha / forest_ha * 100.0
    return out


@st.cache_data(ttl=1800)
def run_live_pipeline_for_circle(
    project_id: str,
    lat: float,
    lon: float,
    radius_m: float,
    start_year: int,
    end_year: int,
    step: int,
    connectivity: int,
):
    if not (HAS_GEEMAP and HAS_RASTERIO and HAS_SCIPY and HAS_PYLANDSTATS):
        raise RuntimeError("Live pipeline requires `geemap`, `rasterio`, `scipy`, and `pylandstats`.")
    ok, msg = init_gee(project_id)
    if not ok:
        raise RuntimeError(msg)

    years = list(range(start_year, end_year + 1, step))
    if years[-1] != end_year:
        years.append(end_year)

    export_scale = max(30, int(round((2.0 * radius_m) / 360.0)))
    context_radius = radius_m + max(600.0, radius_m * 0.45)

    pt = ee.Geometry.Point([lon, lat])
    circle_geom = pt.buffer(radius_m, 1)
    region = pt.buffer(context_radius).bounds()

    bands = []
    for y in years:
        land = _ee_nlcd_year(y)
        valid = land.neq(250).And(land.neq(0))
        simplified = (
            land.remap(FOREST_CODES, [1, 1, 1, 1], 2)
            .updateMask(valid)
            .unmask(0)
            .rename(f"y{y}")
            .toByte()
        )
        bands.append(simplified)
    inside_band = ee.Image.constant(1).clip(circle_geom).unmask(0).toByte().rename("inside")
    stack = ee.Image.cat(bands + [inside_band])

    with tempfile.TemporaryDirectory() as tmpdir:
        tif_path = Path(tmpdir) / "pipeline_stack.tif"
        geemap.ee_export_image(
            stack,
            filename=str(tif_path),
            crs="EPSG:5070",
            scale=export_scale,
            region=region,
            file_per_band=False,
            verbose=False,
        )
        if not tif_path.exists() or tif_path.stat().st_size == 0:
            raise RuntimeError("Earth Engine export failed for this circle.")

        rows = []
        with rasterio.open(tif_path) as src:
            res = (abs(float(src.res[0])), abs(float(src.res[1])))
            inside = src.read(len(years) + 1) == 1
            if not inside.any():
                raise RuntimeError("Circle mask is empty at this resolution.")
            r_idx, c_idx = np.nonzero(inside)
            crop = (slice(r_idx.min(), r_idx.max() + 1), slice(c_idx.min(), c_idx.max() + 1))

            for i, y in enumerate(years, start=1):
                arr = src.read(i)
                m = _calculate_pipeline_metrics_single_year(arr, inside, crop, res, connectivity)
                rows.append(
                    {
                        "year": y,
                        "latitude": lat,
                        "longitude": lon,
                        "radius_m": round(radius_m, 1),
                        "grid_scale_m": export_scale,
                        "connectivity": connectivity,
                        **m,
                    }
                )
    return pd.DataFrame(rows).sort_values("year"), export_scale


# ---------------------------------------------------------------------------
# Spatial Chip Export & PyGuidos MSPA
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800)
def fetch_circle_chip_and_mspa(
    project_id: str,
    lat: float,
    lon: float,
    radius_m: float,
    panel_years: tuple[int, ...],
):
    if not (HAS_GEEMAP and HAS_RASTERIO):
        raise RuntimeError("Spatial panels require `geemap` and `rasterio`.")

    ok, msg = init_gee(project_id)
    if not ok:
        raise RuntimeError(msg)

    export_scale = max(30, int(round((2.0 * radius_m) / 360.0)))
    context_radius = radius_m + max(600.0, radius_m * 0.45)

    pt = ee.Geometry.Point([lon, lat])
    circle_geom = pt.buffer(radius_m, 1)
    region = pt.buffer(context_radius).bounds()

    bands = [_ee_nlcd_year(y).unmask(250).rename(f"nlcd_{y}") for y in panel_years]
    inside_band = ee.Image.constant(1).clip(circle_geom).unmask(0).rename("inside")
    stack_img = ee.Image.cat(bands + [inside_band]).toUint8()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        chip_path = tmp / "circle_chip.tif"
        geemap.ee_export_image(
            stack_img,
            filename=str(chip_path),
            crs="EPSG:5070",
            scale=export_scale,
            region=region,
            file_per_band=False,
            verbose=False,
        )
        if not chip_path.exists() or chip_path.stat().st_size == 0:
            raise RuntimeError("Earth Engine chip export failed for this circle.")

        with rasterio.open(chip_path) as src:
            profile = src.profile.copy()
            landcover = {y: src.read(i + 1) for i, y in enumerate(panel_years)}
            inside = src.read(len(panel_years) + 1) == 1
            t = src.transform
            pixel_ha = abs(t.a * t.e - t.b * t.d) / 10000.0

        mspa_labels = {}
        mspa_summary_rows = []
        used_pyguidos = False
        valid_codes = list(NLCD_CLASSES.keys())

        for y in panel_years:
            lc = landcover[y]
            valid = np.isin(lc, valid_codes)
            trees = np.isin(lc, FOREST_CODES)
            binary = np.where(valid, np.where(trees, 2, 1), 0).astype("uint8")

            labels = np.zeros(lc.shape, dtype="uint8")
            ran_pg = False

            if HAS_PYGUIDOS and trees.any():
                try:
                    in_tif = tmp / f"yr_{y}.tif"
                    with rasterio.open(
                        in_tif, "w", **dict(profile, count=1, dtype="uint8", nodata=0)
                    ) as dst:
                        dst.write(binary, 1)
                    pyguidos_mspa(
                        in_tif,
                        connectivity=8,
                        edge_width=1,
                        transition=True,
                        intext=True,
                        outdir=tmp,
                        statists=False,
                        stat_files=False,
                    )
                    out_tif = tmp / f"yr_{y}_8_1_1_1.tif"
                    if out_tif.exists():
                        with rasterio.open(out_tif) as ds:
                            codes = ds.read(1)
                        for idx, vals in enumerate(MSPA_CLASSES.values(), start=1):
                            labels[np.isin(codes, vals) & (binary == 2)] = idx
                        ran_pg = True
                        used_pyguidos = True
                except Exception:
                    ran_pg = False

            if not ran_pg and HAS_SCIPY:
                struct = ndimage.generate_binary_structure(2, 2)
                core = ndimage.binary_erosion(trees | ~valid, struct, iterations=1, border_value=1) & trees
                labeled_f, n_comp = ndimage.label(trees, struct)
                islet = np.zeros_like(trees, dtype=bool)
                if n_comp > 0:
                    has_core = ndimage.maximum(core.astype(np.uint8), labeled_f, index=np.arange(1, n_comp + 1))
                    islet_ids = np.where(has_core == 0)[0] + 1
                    islet = np.isin(labeled_f, islet_ids)
                edge = trees & ~core & ~islet
                labels[core] = 1
                labels[edge] = 2
                labels[islet] = 4

            mspa_labels[y] = (binary, labels)
            inner_f = int((inside & trees).sum())
            row = {"year": y, "inner_forest_ha": round(inner_f * pixel_ha, 2)}
            for idx, cls_name in enumerate(MSPA_CLASSES, start=1):
                cnt = int((inside & (labels == idx)).sum())
                row[cls_name] = round((cnt / inner_f * 100.0) if inner_f > 0 else 0.0, 2)
            mspa_summary_rows.append(row)

    return {
        "landcover": landcover,
        "inside": inside,
        "mspa_labels": mspa_labels,
        "mspa_summary": pd.DataFrame(mspa_summary_rows),
        "export_scale_m": export_scale,
        "pixel_ha": pixel_ha,
        "used_pyguidos": used_pyguidos,
    }


def render_buffer_change_figure(
    chip: dict, panel_years: list[int], year_from: int, year_to: int, lat: float, lon: float, radius_m: float
):
    landcover = chip["landcover"]
    inside = chip["inside"]
    valid_codes = list(NLCD_CLASSES.keys())

    forest = {y: np.isin(landcover[y], FOREST_CODES) for y in panel_years}
    valid = {y: np.isin(landcover[y], valid_codes) for y in panel_years}
    comparable = inside & valid[year_from] & valid[year_to]
    loss = comparable & forest[year_from] & ~forest[year_to]
    gain = comparable & ~forest[year_from] & forest[year_to]

    ncols = len(panel_years) + 1
    fig, axes = plt.subplots(1, ncols, figsize=(3.9 * ncols, 4.4), constrained_layout=True)

    forest_cmap = ListedColormap(["#eeeeee", "#228b22"])
    forest_cmap.set_bad("#555555")

    for ax, yr in zip(axes[:-1], panel_years):
        disp = np.ma.masked_where(~valid[yr], forest[yr].astype(int))
        ax.imshow(disp, cmap=forest_cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.contour(inside.astype(float), levels=[0.5], colors="black", linewidths=1.1)
        ax.set_title(f"{yr}: Forest", fontsize=10.5, fontweight="bold")
        ax.set_axis_off()

    change = np.zeros(inside.shape, dtype="uint8")
    change[loss] = 1
    change[gain] = 2
    change[inside & ~comparable] = 3

    axes[-1].imshow(
        change,
        cmap=ListedColormap(["#eeeeee", "#dc2626", "#2563eb", "#555555"]),
        vmin=0,
        vmax=3,
        interpolation="nearest",
    )
    axes[-1].contour(inside.astype(float), levels=[0.5], colors="black", linewidths=1.1)
    axes[-1].set_title(f"{year_from}-{year_to}: Change", fontsize=10.5, fontweight="bold")
    axes[-1].set_axis_off()
    axes[-1].legend(
        handles=[
            Patch(color="#dc2626", label="Forest loss"),
            Patch(color="#2563eb", label="Forest gain"),
            Patch(color="#555555", label="Invalid data"),
        ],
        loc="lower left",
        fontsize=8,
    )
    fig.suptitle(
        f"Study Area ({lat:.4f}, {lon:.4f}, r={radius_m/1000:.2f} km) — {chip['export_scale_m']} m Grid",
        fontsize=11,
        fontweight="bold",
    )
    return fig


def render_mspa_panels_figure(chip: dict, panel_years: list[int], lat: float, lon: float, radius_m: float):
    cmap = ListedColormap(MSPA_COLORS)
    cmap.set_bad("#333333")
    forest_cmap = ListedColormap(["#333333", "#eeeeee", "#228b22"])
    inside = chip["inside"]

    ncols = len(panel_years)
    fig, axes = plt.subplots(2, ncols, figsize=(4.1 * ncols, 7.6), squeeze=False)

    for col_idx, yr in enumerate(panel_years):
        binary, labels = chip["mspa_labels"][yr]
        axes[0, col_idx].imshow(binary, cmap=forest_cmap, vmin=0, vmax=2, interpolation="nearest")
        axes[0, col_idx].contour(inside.astype(float), levels=[0.5], colors="black", linewidths=1.0)
        axes[0, col_idx].set_title(f"{yr}: Forest Input", fontsize=10, fontweight="bold")

        axes[1, col_idx].imshow(
            np.ma.masked_where(binary == 0, labels),
            cmap=cmap,
            vmin=0,
            vmax=7,
            interpolation="nearest",
        )
        axes[1, col_idx].contour(inside.astype(float), levels=[0.5], colors="black", linewidths=1.0)
        axes[1, col_idx].set_title(f"{yr}: MSPA Morphology", fontsize=10, fontweight="bold")

    for ax in axes.flat:
        ax.set_axis_off()

    legend = [Patch(color=MSPA_COLORS[0], label="Nonforest")] + [
        Patch(color=MSPA_COLORS[i], label=name)
        for i, name in enumerate(MSPA_CLASSES, start=1)
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=9)
    mode = "PyGuidos MSPA" if chip["used_pyguidos"] else "Morphological Core/Edge/Islet"
    fig.suptitle(
        f"Morphological Spatial Pattern Analysis ({lat:.4f}, {lon:.4f}, r={radius_m/1000:.2f} km) — {mode}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    return fig


def plotly_layout(fig, title: str, height: int = 360):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=height,
        margin=dict(l=16, r=16, t=46, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.22)")
    return fig


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "circle" not in st.session_state:
    st.session_state["circle"] = {
        "lat": 39.0350,
        "lon": -86.3250,
        "radius_m": 4000.0,
        "label": "Hoosier National Forest (Deam Wilderness)",
    }

if "map_view" not in st.session_state:
    st.session_state["map_view"] = {
        "lat": float(st.session_state["circle"]["lat"]),
        "lon": float(st.session_state["circle"]["lon"]),
        "zoom": 12,
    }

# ---------------------------------------------------------------------------
# Sidebar — Mission Control
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌲 Indiana Forest Intelligence")
    _cloud_sa, _cloud_proj = _load_gee_service_account_from_secrets()
    if _cloud_sa:
        gee_project_input = _cloud_proj
        st.caption(f"Cloud Earth Engine active (`{gee_project_input or 'service-account'}`)")
    else:
        gee_project_input = st.text_input(
            "Google Earth Engine Project ID",
            value=str(DEFAULT_GEE_PROJECT),
            help="Authenticate once in Terminal via `earthengine authenticate`.",
        )
    gee_ok, gee_msg = init_gee(gee_project_input)

    st.divider()
    st.markdown("**1. Study Area in Indiana**")
    preset_choice = st.selectbox("Quick-jump Indiana region", list(INDIANA_PRESETS.keys()))
    if preset_choice != "Custom Drawn Circle" and INDIANA_PRESETS[preset_choice] is not None:
        plat, plon, prad = INDIANA_PRESETS[preset_choice]
        if st.button("Jump to preset region", use_container_width=True):
            st.session_state["circle"] = {
                "lat": plat,
                "lon": plon,
                "radius_m": prad,
                "label": preset_choice,
            }
            st.session_state["map_view"] = {
                "lat": plat,
                "lon": plon,
                "zoom": 12 if prad <= 5000 else 10,
            }
            st.rerun()

    c_now = st.session_state["circle"]
    man_lat = st.number_input("Center latitude", value=float(c_now["lat"]), format="%.5f")
    man_lon = st.number_input("Center longitude", value=float(c_now["lon"]), format="%.5f")
    man_rad_km = st.number_input(
        "Radius (km)",
        min_value=0.1,
        max_value=150.0,
        value=round(float(c_now["radius_m"]) / 1000.0, 2),
        step=0.5,
    )
    if st.button("Apply coordinates", use_container_width=True):
        new_rad = man_rad_km * 1000.0
        st.session_state["circle"] = {
            "lat": man_lat,
            "lon": man_lon,
            "radius_m": new_rad,
            "label": "Custom Region",
        }
        st.session_state["map_view"] = {
            "lat": man_lat,
            "lon": man_lon,
            "zoom": 12 if new_rad <= 5000 else (10 if new_rad <= 25000 else 8),
        }
        st.rerun()

    avail_years = get_available_nlcd_years(gee_project_input) if gee_ok else list(range(1985, 2025))
    min_yr, max_yr = int(min(avail_years)), int(max(avail_years))

    st.divider()
    st.markdown("**2. Temporal & Edge Parameters**")
    display_year = st.slider("Snapshot year (default: latest)", min_yr, max_yr, max_yr)
    loss_range = st.slider(
        "Loss / gain window",
        min_yr,
        max_yr,
        (min_yr, max_yr),
        help="Select any start and end year across the full available NLCD record.",
    )
    year_from, year_to = int(loss_range[0]), int(loss_range[1])

    ts_range = st.slider("Trend window", min_yr, max_yr, (min_yr, max_yr))
    tc1, tc2 = st.columns(2)
    with tc1:
        ts_step = st.selectbox("Trend step", [1, 2, 5], index=1, format_func=lambda s: f"{s} yr")
    with tc2:
        edge_depth_m = st.selectbox("Edge buffer", [30, 60, 90], index=0, format_func=lambda m: f"{m} m")
    edge_depth_px = edge_depth_m // 30

    st.divider()
    run_analysis = st.button(
        "Run Forest Intelligence Analysis",
        type="primary",
        use_container_width=True,
        disabled=not gee_ok,
    )

active_c = st.session_state["circle"]
c_lat = float(active_c["lat"])
c_lon = float(active_c["lon"])
c_rad_m = float(active_c["radius_m"])
c_label = str(active_c.get("label", "Custom Region"))
c_area_ha = np.pi * (c_rad_m ** 2) / 10000.0

# ---------------------------------------------------------------------------
# Executive Header Banner
# ---------------------------------------------------------------------------
gee_pill = (
    f'<span class="pill pill-green">&#9679; Earth Engine Live ({gee_project_input or "default"})</span>'
    if gee_ok
    else f'<span class="pill pill-amber">&#9679; Earth Engine Offline — {gee_msg}</span>'
)
st.markdown(
    f"""
    <div class="header-card">
        <div class="header-eyebrow">Geospatial Forestry &amp; Conservation Analytics &middot; USGS Annual NLCD (1985–2024)</div>
        <div class="header-title">Indiana Forest Fragmentation &amp; Disturbance Intelligence</div>
        <p class="header-sub">
            Interactive statewide monitoring workspace for canopy integrity, disturbance drivers,
            morphological spatial pattern analysis (MSPA), and landscape-ecology metrics across any user-defined area in Indiana.
        </p>
        <div class="badge-row">
            {gee_pill}
            <span class="pill pill-slate">Region: {c_label}</span>
            <span class="pill pill-slate">Center: {c_lat:.4f}, {c_lon:.4f}</span>
            <span class="pill pill-slate">Radius: {c_rad_m/1000:.2f} km (~{c_area_ha:,.1f} ha)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not HAS_PLOTLY:
    st.warning("Install `plotly` (`pip install plotly`) for interactive hover charts. Falling back to basic charts where needed.")

# ---------------------------------------------------------------------------
# SECTION 1: Interactive Statewide Map & Layer Control
# ---------------------------------------------------------------------------
st.markdown('<div class="sec-head">1. Statewide Map &amp; Area-of-Interest Selector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sec-sub">Select the circle icon in the top-left map toolbar and drag anywhere inside Indiana to redefine your study area.</div>',
    unsafe_allow_html=True,
)

if not (HAS_FOLIUM and HAS_ST_FOLIUM):
    st.error("Install `folium` and `streamlit-folium` (`pip install folium streamlit-folium`) to render the interactive map.")
else:
    mc, mv = st.columns([1.0, 3.0])
    with mc:
        st.markdown("**Map Controls**")
        st.caption("Toggle layers (top-right) and drag the **Overlay Opacity** slider (bottom-left) directly inside the map—zero reload or camera jump.")
        basemap = st.selectbox("Default basemap", ["Satellite (Esri)", "Topographic (OpenTopo)", "Street (OSM)", "Light Canvas"])
        clip_circle = st.checkbox("Clip overlays to circle", value=False)
        opacity = 0.55

        st.markdown(
            f"""
            <div style="font-size:0.81rem;line-height:1.7;margin:0.55rem 0 0.8rem 0;padding:0.65rem 0.8rem;
                        border-radius:10px;border:1px solid rgba(148,163,184,0.24);">
                <b>Layer Legend</b><br>
                <span style="color:#166534;">&#9632;</span> Core interior ({edge_depth_m}m)<br>
                <span style="color:#f59e0b;">&#9632;</span> Edge / fragmented canopy<br>
                <span style="color:#228b22;">&#9632;</span> Total forest canopy<br>
                <span style="color:#dc2626;">&#9632;</span> Canopy loss ({year_from}–{year_to})<br>
                <span style="color:#2563eb;">&#9632;</span> Canopy gain ({year_from}–{year_to})<br>
                <span style="color:#facc15;">&#9633;</span> Study circle &amp; Indiana border
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Analyze This Region", type="primary", use_container_width=True, disabled=not gee_ok):
            run_analysis = True

    with mv:
        view = st.session_state["map_view"]
        m = folium.Map(
            location=[float(view["lat"]), float(view["lon"])],
            zoom_start=int(view["zoom"]),
            tiles=None,
            control_scale=True,
        )
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Satellite (Esri)",
            overlay=False,
            show=(basemap == "Satellite (Esri)"),
        ).add_to(m)
        folium.TileLayer(
            tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
            attr="OpenTopoMap",
            name="Topographic (OpenTopo)",
            overlay=False,
            show=(basemap == "Topographic (OpenTopo)"),
        ).add_to(m)
        folium.TileLayer(
            tiles="OpenStreetMap",
            name="Street (OSM)",
            overlay=False,
            show=(basemap == "Street (OSM)"),
        ).add_to(m)
        folium.TileLayer(
            tiles="CartoDB positron",
            name="Light Canvas",
            overlay=False,
            show=(basemap == "Light Canvas"),
        ).add_to(m)

        in_geojson = get_indiana_boundary_geojson(gee_project_input) if gee_ok else None
        if in_geojson:
            folium.GeoJson(
                in_geojson,
                name="Indiana State Boundary",
                style_function=lambda _: {"color": "#facc15", "weight": 2.0, "fillOpacity": 0.0},
            ).add_to(m)
        else:
            folium.PolyLine(INDIANA_OUTLINE_FALLBACK, color="#facc15", weight=2).add_to(m)

        gee_layer_vars = []
        if gee_ok:
            try:
                tiles = get_statewide_gee_tile_urls(
                    gee_project_input, display_year, year_from, year_to,
                    edge_depth_px, clip_circle, c_lat, c_lon, c_rad_m,
                )
                l_forest = folium.TileLayer(
                    tiles=tiles["forest"], attr="USGS NLCD",
                    name=f"Total forest cover ({display_year})",
                    overlay=True, show=True, opacity=opacity,
                ).add_to(m)
                l_frag = folium.TileLayer(
                    tiles=tiles["frag"], attr="USGS NLCD",
                    name=f"Core vs. Edge ({display_year})",
                    overlay=True, show=False, opacity=opacity,
                ).add_to(m)
                l_loss = folium.TileLayer(
                    tiles=tiles["loss"], attr="USGS NLCD",
                    name=f"Forest loss {year_from}-{year_to} (red)",
                    overlay=True, show=False, opacity=opacity,
                ).add_to(m)
                l_gain = folium.TileLayer(
                    tiles=tiles["gain"], attr="USGS NLCD",
                    name=f"Forest gain {year_from}-{year_to} (blue)",
                    overlay=True, show=False, opacity=opacity,
                ).add_to(m)
                gee_layer_vars = [
                    l_forest.get_name(),
                    l_frag.get_name(),
                    l_loss.get_name(),
                    l_gain.get_name(),
                ]
            except Exception as exc:
                st.error(f"Could not load GEE map tiles: {exc}")

        folium.Circle(
            location=[c_lat, c_lon],
            radius=c_rad_m,
            color="#facc15" if basemap == "Satellite (Esri)" else "#0f172a",
            weight=2.8,
            fill=True,
            fill_opacity=0.05,
            tooltip=f"{c_label}: r={c_rad_m/1000:.2f} km (~{c_area_ha:,.1f} ha)",
        ).add_to(m)

        Draw(
            export=False,
            position="topleft",
            draw_options={
                "polyline": False,
                "polygon": False,
                "rectangle": False,
                "marker": False,
                "circlemarker": False,
                "circle": {"shapeOptions": {"color": "#facc15", "weight": 2.5, "fillOpacity": 0.08}},
            },
            edit_options={"edit": False, "remove": False},
        ).add_to(m)

        folium.LayerControl(collapsed=False).add_to(m)

        if gee_layer_vars:
            opacity_html = f'''
            <div id="gee-opacity-box" style="
                position: fixed; bottom: 28px; left: 12px; z-index: 9999;
                background: rgba(255, 255, 255, 0.92); color: #1e293b;
                padding: 8px 12px; border-radius: 8px;
                border: 1px solid rgba(15, 23, 42, 0.18);
                box-shadow: 0 2px 8px rgba(0,0,0,0.18);
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                font-size: 12px; min-width: 175px;">
                <div style="display:flex;justify-content:space-between;font-weight:600;margin-bottom:4px;">
                    <span>Overlay Opacity</span>
                    <span id="gee-opacity-val">{int(opacity * 100)}%</span>
                </div>
                <input id="gee-opacity-slider" type="range" min="0.05" max="1.0" step="0.05"
                       value="{opacity:.2f}" style="width:100%;cursor:pointer;accent-color:#16a34a;">
            </div>
            '''
            set_calls = "\n".join(
                f"if (typeof {v} !== 'undefined') {{ {v}.setOpacity(val); }}"
                for v in gee_layer_vars
            )
            opacity_js = f'''
            (function() {{
                var box = document.getElementById('gee-opacity-box');
                var slider = document.getElementById('gee-opacity-slider');
                var label = document.getElementById('gee-opacity-val');
                if (box && typeof L !== 'undefined' && L.DomEvent) {{
                    L.DomEvent.disableClickPropagation(box);
                    L.DomEvent.disableScrollPropagation(box);
                }}
                if (slider) {{
                    slider.addEventListener('input', function(e) {{
                        var val = parseFloat(e.target.value);
                        if (label) {{ label.textContent = Math.round(val * 100) + '%'; }}
                        {set_calls}
                    }});
                }}
            }})();
            '''
            m.get_root().html.add_child(folium.Element(opacity_html))
            m.get_root().script.add_child(folium.Element(opacity_js))

        map_res = st_folium(
            m,
            width=None,
            height=540,
            returned_objects=["last_active_drawing"],
            key="indiana_intel_map",
        )

        drawing = map_res.get("last_active_drawing") if isinstance(map_res, dict) else None
        if drawing and drawing.get("geometry", {}).get("type") == "Point":
            new_rad = drawing.get("properties", {}).get("radius")
            coords = drawing["geometry"].get("coordinates")
            if new_rad and coords and len(coords) == 2:
                new_lon, new_lat = float(coords[0]), float(coords[1])
                new_rad_m = float(new_rad)
                if (
                    abs(new_lat - c_lat) > 1e-5
                    or abs(new_lon - c_lon) > 1e-5
                    or abs(new_rad_m - c_rad_m) > 5.0
                ):
                    st.session_state["circle"] = {
                        "lat": new_lat,
                        "lon": new_lon,
                        "radius_m": new_rad_m,
                        "label": "Custom Drawn Circle",
                    }
                    st.session_state["map_view"] = {
                        "lat": new_lat,
                        "lon": new_lon,
                        "zoom": zoom_for_radius(new_rad_m),
                    }
                    st.rerun()

# Execute main analysis
if run_analysis and gee_ok:
    with st.spinner("Running Google Earth Engine forest intelligence analysis..."):
        try:
            stats, lc_df, dest_df = compute_circle_analysis_gee(
                gee_project_input, c_lat, c_lon, c_rad_m,
                display_year, year_from, year_to, edge_depth_px,
            )
            ts_df = compute_circle_timeseries_gee(
                gee_project_input, c_lat, c_lon, c_rad_m,
                ts_range[0], ts_range[1], ts_step, edge_depth_px,
            )
            st.session_state["intel"] = {
                "circle": (c_lat, c_lon, c_rad_m, c_label),
                "years": (display_year, year_from, year_to, edge_depth_m),
                "stats": stats,
                "lc_df": lc_df,
                "dest_df": dest_df,
                "ts_df": ts_df,
            }
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

# ---------------------------------------------------------------------------
# SECTION 2: Executive Scorecard & Automated Ecological Brief
# ---------------------------------------------------------------------------
intel = st.session_state.get("intel")
if not intel:
    st.info("Draw any circle on the Indiana map (or pick a preset in the sidebar) and click **Analyze This Region** to generate the full intelligence report.")
else:
    s = intel["stats"]
    y_disp, y_a, y_b, ed_m = intel["years"]
    i_lat, i_lon, i_rad, i_lbl = intel["circle"]
    ts_df = intel["ts_df"]
    lc_df = intel["lc_df"]
    dest_df = intel["dest_df"]

    score, rating, score_color = compute_integrity_score(s, ts_df)
    brief_html = build_executive_brief(s, ts_df, dest_df, y_disp, y_a, y_b, ed_m)
    briefing_doc = build_html_briefing(
        i_lat, i_lon, i_rad, score, rating, brief_html, s, lc_df, dest_df, y_disp, y_a, y_b, ed_m
    )

    st.markdown('<div class="sec-head">2. Executive Scorecard &amp; Management Brief</div>', unsafe_allow_html=True)

    sc_col, kpi_col = st.columns([1.05, 3.95])
    with sc_col:
        st.markdown(
            f"""
            <div class="score-card">
                <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;opacity:0.72;">Forest Integrity Score</div>
                <div class="score-num" style="color:{score_color};">{score}<span style="font-size:1rem;opacity:0.6;">/100</span></div>
                <div style="font-size:0.82rem;font-weight:600;color:{score_color};">{rating}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi_col:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(f"Forest Area ({y_disp})", f"{s['forest_disp_ha']:,.1f} ha", delta=f"{s['forest_pct']:.1f}% cover")
        k2.metric(f"Core Interior ({ed_m}m)", f"{s['core_disp_ha']:,.1f} ha", delta=f"{s['core_pct_forest']:.1f}% of forest")
        k3.metric(
            f"Canopy Loss ({y_a}-{y_b})",
            f"{s['loss_ha']:,.2f} ha",
            delta=f"-{(s['loss_ha']/s['forest_a_ha']*100.0):.2f}%" if s["forest_a_ha"] > 0 else None,
            delta_color="inverse",
        )
        k4.metric(f"Net Change ({y_a}-{y_b})", f"{s['net_ha']:+,.2f} ha", delta=f"+{s['gain_ha']:,.2f} ha gain")
        if s["patch_count"] is not None:
            k5.metric(f"Forest Patches ({y_disp})", f"{s['patch_count']:,}", delta=f"Max {s['largest_patch_ha']:,.1f} ha")
        else:
            k5.metric(f"Edge Forest ({ed_m}m)", f"{s['edge_disp_ha']:,.1f} ha", delta=f"{s['edge_pct_forest']:.1f}% of forest")

    st.markdown(f'<div class="brief-box"><b>Automated Ecological Brief:</b> {brief_html}</div>', unsafe_allow_html=True)

    ex1, ex2 = st.columns([1, 4])
    with ex1:
        st.download_button(
            "Download Executive Briefing (HTML)",
            data=briefing_doc.encode("utf-8"),
            file_name=f"indiana_forest_briefing_{y_disp}.html",
            mime="text/html",
            use_container_width=True,
        )

    # -----------------------------------------------------------------------
    # SECTION 3: Canopy & Structural Trajectory (Interactive Plotly 2x2 Grid)
    # -----------------------------------------------------------------------
    st.markdown('<div class="sec-head">3. Long-Term Canopy &amp; Structural Trajectory (1985–2024)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">Interactive hover charts tracking total canopy, interior core habitat, disturbance spikes, and structural integrity.</div>',
        unsafe_allow_html=True,
    )

    if HAS_PLOTLY and not ts_df.empty:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=ts_df["year"], y=ts_df["forest_area_ha"], name="Total Forest (ha)",
                line=dict(color="#15803d", width=2.8), mode="lines+markers", marker=dict(size=5),
            ))
            fig1.add_trace(go.Scatter(
                x=ts_df["year"], y=ts_df["core_area_ha"], name=f"Core Interior ({ed_m}m)",
                line=dict(color="#166534", width=2.4, dash="dash"), fill="tonexty",
                fillcolor="rgba(245, 158, 11, 0.22)", mode="lines+markers", marker=dict(size=4),
            ))
            plotly_layout(fig1, "Total Forest vs. Core Interior Area (shaded = Edge)")
            fig1.update_yaxes(title="Area (ha)", rangemode="tozero")
            st.plotly_chart(fig1, use_container_width=True)

        with r1c2:
            chg_df = ts_df.iloc[1:] if len(ts_df) > 1 else ts_df
            fig2 = go.Figure(go.Bar(
                x=chg_df["year"],
                y=chg_df["period_net_change_ha"],
                marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in chg_df["period_net_change_ha"]],
                name="Net Change (ha)",
            ))
            fig2.add_hline(y=0, line_color="#64748b", line_width=1)
            plotly_layout(fig2, "Period-to-Period Net Forest Change (Disturbance Spikes)")
            fig2.update_yaxes(title="Net Change (ha)")
            st.plotly_chart(fig2, use_container_width=True)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=ts_df["year"], y=ts_df["core_pct_forest"], name=f"Core Interior ({ed_m}m)",
                stackgroup="one", line=dict(color="#166534", width=1.5), fillcolor="rgba(22,101,52,0.75)",
            ))
            fig3.add_trace(go.Scatter(
                x=ts_df["year"], y=ts_df["edge_pct_forest"], name="Edge / Fragmented",
                stackgroup="one", line=dict(color="#f59e0b", width=1.5), fillcolor="rgba(245,158,11,0.75)",
            ))
            plotly_layout(fig3, "Structural Share: Core vs. Edge (% of Forest)")
            fig3.update_yaxes(title="% of Forest", range=[0, 100])
            st.plotly_chart(fig3, use_container_width=True)

        with r2c2:
            fig4 = make_subplots(specs=[[{"secondary_y": True}]])
            fig4.add_trace(
                go.Scatter(x=ts_df["year"], y=ts_df["forest_pct"], name="Forest Cover (%)", line=dict(color="#2563eb", width=2.6)),
                secondary_y=False,
            )
            fig4.add_trace(
                go.Scatter(x=ts_df["year"], y=ts_df["core_to_edge_ratio"], name="Core / Edge Ratio", line=dict(color="#7c3aed", width=2.2, dash="dot")),
                secondary_y=True,
            )
            plotly_layout(fig4, "Canopy Cover % & Core-to-Edge Integrity Ratio")
            fig4.update_yaxes(title_text="Forest Cover (%)", secondary_y=False)
            fig4.update_yaxes(title_text="Core / Edge Ratio", secondary_y=True, showgrid=False)
            st.plotly_chart(fig4, use_container_width=True)

        with st.expander("Inspect & export multi-year time-series table", expanded=False):
            st.dataframe(ts_df, hide_index=True, use_container_width=True)
            st.download_button(
                "Download trends CSV",
                data=ts_df.to_csv(index=False).encode("utf-8"),
                file_name=f"indiana_trends_{i_lat:.3f}_{i_lon:.3f}.csv",
                mime="text/csv",
            )

    # -----------------------------------------------------------------------
    # SECTION 4: Landscape Composition & Forest-Loss Drivers
    # -----------------------------------------------------------------------
    st.markdown('<div class="sec-head">4. Landscape Composition &amp; Drivers of Forest Loss</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sec-sub">USGS NLCD land-cover portfolio in {y_disp} alongside land-use drivers replacing lost canopy between {y_a} and {y_b}.</div>',
        unsafe_allow_html=True,
    )

    lc_col, dr_col = st.columns(2)
    with lc_col:
        if lc_df.empty:
            st.info("No valid NLCD land-cover pixels found inside the circle.")
        elif HAS_PLOTLY:
            top_lc = lc_df.head(10).iloc[::-1]
            fig_lc = go.Figure(go.Bar(
                x=top_lc["pct_circle"],
                y=top_lc["class_name"],
                orientation="h",
                marker_color=[NLCD_PALETTE.get(c, "#64748b") for c in top_lc["class_name"]],
                text=[f"{p:.1f}% ({a:,.0f} ha)" for p, a in zip(top_lc["pct_circle"], top_lc["area_ha"])],
                textposition="outside",
            ))
            plotly_layout(fig_lc, f"USGS NLCD Land-Cover Mix ({y_disp})", height=390)
            fig_lc.update_xaxes(title="% of Study Area", range=[0, max(35, top_lc["pct_circle"].max() * 1.28)])
            fig_lc.update_yaxes(showgrid=False)
            st.plotly_chart(fig_lc, use_container_width=True)
        with st.expander("Full NLCD land-cover table", expanded=False):
            st.dataframe(lc_df, hide_index=True, use_container_width=True)

    with dr_col:
        if y_a == y_b:
            st.info("Choose two different Loss From / Loss To years in the sidebar to analyze disturbance drivers.")
        elif dest_df.empty:
            st.success(f"No mapped forest loss detected inside the study circle between {y_a} and {y_b}.")
        elif HAS_PLOTLY:
            drv_df = dest_df.groupby("driver", as_index=False)["area_ha"].sum().sort_values("area_ha", ascending=True)
            fig_drv = go.Figure(go.Bar(
                x=drv_df["area_ha"],
                y=drv_df["driver"],
                orientation="h",
                marker_color=[DRIVER_COLORS.get(d, "#64748b") for d in drv_df["driver"]],
                text=[f"{a:.2f} ha" for a in drv_df["area_ha"]],
                textposition="outside",
            ))
            plotly_layout(fig_drv, f"Primary Drivers of Canopy Loss ({y_a} to {y_b})", height=390)
            fig_drv.update_xaxes(title="Converted Forest Area (ha)", range=[0, drv_df["area_ha"].max() * 1.28])
            fig_drv.update_yaxes(showgrid=False)
            st.plotly_chart(fig_drv, use_container_width=True)
            with st.expander("Detailed NLCD forest-loss destinations", expanded=False):
                st.dataframe(dest_df, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# SECTION 5: Spatial Raster & PyGuidos MSPA Morphology (Any Years 1985-2024)
# ---------------------------------------------------------------------------
st.markdown('<div class="sec-head">5. Spatial Forest-Change &amp; PyGuidos MSPA Morphology</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sec-sub">On-demand 30 m pixel maps for any 2–5 years across 1985–2024: inside-circle loss/gain panels and 7-class PyGuidos MSPA classification.</div>',
    unsafe_allow_html=True,
)

if not gee_ok:
    st.info("Connect Google Earth Engine in the sidebar to generate spatial raster panels.")
elif not (HAS_RASTERIO and HAS_MPL and HAS_GEEMAP):
    st.error("Spatial panels require `geemap`, `rasterio`, and `matplotlib`.")
else:
    sp1, sp2, sp3, sp4 = st.columns([0.95, 0.95, 2.0, 1.2])
    with sp1:
        p_from = st.selectbox("Panel loss from", avail_years, index=avail_years.index(year_from), key="sp_from")
    with sp2:
        p_to = st.selectbox("Panel loss to", avail_years, index=avail_years.index(year_to), key="sp_to")
    with sp3:
        mid_yr = avail_years[len(avail_years) // 2]
        default_yrs = sorted({p_from, mid_yr, p_to})
        panel_yrs = st.multiselect(
            f"Panel years (2–5 years, {min_yr}–{max_yr})",
            avail_years,
            default=default_yrs,
            max_selections=5,
            key="sp_yrs",
        )
    with sp4:
        st.write("")
        gen_panels = st.button("Generate Spatial & MSPA", type="primary", use_container_width=True)

    req_years = sorted(set(panel_yrs) | {p_from, p_to})
    if gen_panels:
        if p_from == p_to:
            st.warning("Pick two different years for Panel Loss From and Panel Loss To.")
        else:
            with st.spinner(f"Exporting NLCD chip ({len(req_years)} years) and computing PyGuidos MSPA..."):
                try:
                    chip = fetch_circle_chip_and_mspa(gee_project_input, c_lat, c_lon, c_rad_m, tuple(req_years))
                    st.session_state["spatial_chip"] = {
                        "chip": chip,
                        "years": req_years,
                        "change": (p_from, p_to),
                        "circle": (c_lat, c_lon, c_rad_m),
                    }
                except Exception as exc:
                    st.error(f"Spatial panel generation failed: {exc}")

    if "spatial_chip" in st.session_state:
        sc = st.session_state["spatial_chip"]
        chip, yrs = sc["chip"], sc["years"]
        y_a, y_b = sc["change"]
        d_lat, d_lon, d_rad = sc["circle"]

        chg_fig = render_buffer_change_figure(chip, yrs, y_a, y_b, d_lat, d_lon, d_rad)
        chg_png = fig_to_png_bytes(chg_fig)
        st.pyplot(chg_fig, use_container_width=True)
        plt.close(chg_fig)

        mspa_fig = render_mspa_panels_figure(chip, yrs, d_lat, d_lon, d_rad)
        mspa_png = fig_to_png_bytes(mspa_fig)
        st.pyplot(mspa_fig, use_container_width=True)
        plt.close(mspa_fig)

        dl1, dl2, _ = st.columns([1.2, 1.2, 2.6])
        with dl1:
            st.download_button("Download Change Map (PNG)", data=chg_png, file_name=f"forest_change_{y_a}_{y_b}.png", mime="image/png", use_container_width=True)
        with dl2:
            st.download_button("Download MSPA Map (PNG)", data=mspa_png, file_name=f"mspa_{yrs[0]}_{yrs[-1]}.png", mime="image/png", use_container_width=True)

        ms_df = chip["mspa_summary"]
        ms_left, ms_right = st.columns([1.3, 1.0])
        with ms_left:
            if HAS_PLOTLY:
                fig_ms = go.Figure()
                for idx, cls_name in enumerate(MSPA_CLASSES, start=1):
                    if ms_df[cls_name].sum() > 0:
                        fig_ms.add_trace(go.Bar(
                            x=ms_df["year"].astype(str), y=ms_df[cls_name],
                            name=cls_name, marker_color=MSPA_COLORS[idx],
                        ))
                fig_ms.update_layout(barmode="stack")
                plotly_layout(fig_ms, "MSPA Morphological Breakdown (% of Forest)", height=330)
                fig_ms.update_yaxes(title="% of Forest", range=[0, 105])
                st.plotly_chart(fig_ms, use_container_width=True)
        with ms_right:
            st.markdown("**MSPA Class Summary (% of Forest)**")
            st.dataframe(ms_df, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# SECTION 6: Landscape Ecology Deep Dive (Live PyLandStats + SciPy Pipeline)
# ---------------------------------------------------------------------------
st.markdown('<div class="sec-head">6. Landscape Ecology Deep Dive (PyLandStats &amp; SciPy)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sec-sub">Full patch-level fragmentation engine (patch count, mean patch area, largest patch index, edge density, and 1/2/3-pixel core habitat sensitivity) computed live on your selected circle.</div>',
    unsafe_allow_html=True,
)

if not gee_ok:
    st.info("Connect Google Earth Engine in the sidebar to run the live PyLandStats pipeline.")
elif not (HAS_PYLANDSTATS and HAS_SCIPY and HAS_RASTERIO and HAS_GEEMAP):
    st.error("Landscape ecology pipeline requires `geemap`, `rasterio`, `scipy`, and `pylandstats`.")
else:
    p1, p2, p3, p4 = st.columns([1.6, 0.9, 0.9, 1.2])
    with p1:
        pipe_range = st.slider("Pipeline year range", min_yr, max_yr, (max(min_yr, max_yr - 9), max_yr), key="pipe_yr_rng")
    with p2:
        pipe_step = st.selectbox("Step", [1, 2, 5], index=0, format_func=lambda s: f"{s} yr", key="pipe_step")
    with p3:
        pipe_conn = st.selectbox("Connectivity", [4, 8], index=0, format_func=lambda c: f"{c}-way", key="pipe_conn")
    with p4:
        st.write("")
        run_pipe = st.button("Run Landscape Pipeline", type="primary", use_container_width=True)

    if run_pipe:
        with st.spinner("Exporting binary forest stack and computing PyLandStats + SciPy metrics..."):
            try:
                pipe_df, grid_m = run_live_pipeline_for_circle(
                    gee_project_input, c_lat, c_lon, c_rad_m,
                    pipe_range[0], pipe_range[1], pipe_step, pipe_conn,
                )
                st.session_state["pipe_result"] = {"df": pipe_df, "grid_m": grid_m}
            except Exception as exc:
                st.error(f"Pipeline run failed: {exc}")

    if "pipe_result" in st.session_state:
        pdf = st.session_state["pipe_result"]["df"]
        grid_m = st.session_state["pipe_result"]["grid_m"]
        metric_labels = {
            **PIPELINE_METRIC_NAMES,
            "core_area_ha_d1": f"Core area, {grid_m} m edge (ha)",
            "core_area_ha_d2": f"Core area, {2*grid_m} m edge (ha)",
            "core_area_ha_d3": f"Core area, {3*grid_m} m edge (ha)",
            "core_pct_d1": f"Core % of forest, {grid_m} m edge",
            "core_pct_d2": f"Core % of forest, {2*grid_m} m edge",
            "core_pct_d3": f"Core % of forest, {3*grid_m} m edge",
        }
        avail = [m for m in metric_labels if m in pdf.columns]
        chosen_m = st.selectbox("Select landscape metric", avail, format_func=lambda m: metric_labels[m])

        pl_left, pl_right = st.columns(2)
        if HAS_PLOTLY:
            with pl_left:
                fig_m = go.Figure(go.Scatter(
                    x=pdf["year"], y=pdf[chosen_m], mode="lines+markers",
                    line=dict(color="#0f766e", width=2.6), marker=dict(size=6),
                    name=metric_labels[chosen_m],
                ))
                plotly_layout(fig_m, metric_labels[chosen_m])
                fig_m.update_yaxes(title=metric_labels[chosen_m])
                st.plotly_chart(fig_m, use_container_width=True)

            with pl_right:
                fig_s = go.Figure()
                fig_s.add_trace(go.Scatter(x=pdf["year"], y=pdf["core_pct_d1"], name=f"{grid_m} m edge", line=dict(color="#166534", width=2.5), mode="lines+markers"))
                fig_s.add_trace(go.Scatter(x=pdf["year"], y=pdf["core_pct_d2"], name=f"{2*grid_m} m edge", line=dict(color="#0284c7", width=2.2, dash="dash"), mode="lines+markers"))
                fig_s.add_trace(go.Scatter(x=pdf["year"], y=pdf["core_pct_d3"], name=f"{3*grid_m} m edge", line=dict(color="#7c3aed", width=2.2, dash="dot"), mode="lines+markers"))
                plotly_layout(fig_s, "Edge-Effect Sensitivity: Core Habitat % by Buffer Depth")
                fig_s.update_yaxes(title="Core % of Forest", range=[0, 105])
                st.plotly_chart(fig_s, use_container_width=True)

        with st.expander("View & download full PyLandStats fragmentation_metrics CSV", expanded=False):
            st.dataframe(pdf, hide_index=True, use_container_width=True)
            st.download_button(
                "Download fragmentation_metrics CSV",
                data=pdf.to_csv(index=False).encode("utf-8"),
                file_name=f"fragmentation_metrics_{c_lat:.3f}_{c_lon:.3f}.csv",
                mime="text/csv",
            )
