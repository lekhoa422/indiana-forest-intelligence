# Indiana Forest Intelligence

Interactive single-page geospatial analytics platform for monitoring forest fragmentation, canopy disturbance, and land-use transitions across Indiana (**1985–2024**) using **Google Earth Engine**, **USGS Annual NLCD**, **PyGuidos MSPA**, and **PyLandStats**.

## Features

- **Statewide Interactive Map (`dashboard.py`)**: Drag a circle of any size anywhere in Indiana (or jump to preset forests such as Hoosier National Forest, Brown County, Morgan-Monroe, and Purdue/Tippecanoe), toggle live GEE layers (**Total Forest Cover**, **Core vs. Edge**, **Forest Loss**, **Forest Gain**), and adjust overlay opacity client-side with zero reload or flicker.
- **Executive Scorecard & Ecological Brief**: Composite Forest Integrity Score (0–100), key canopy metrics, automated management summary, and one-click **Executive Briefing (HTML)** export.
- **Multi-Year Trends (1985–2024)**: Interactive Plotly charts tracking total vs. core interior forest, period-to-period net change spikes, core vs. edge structural share, and core-to-edge integrity ratio.
- **Land-Cover & Loss Drivers**: USGS NLCD land-cover portfolio and management driver attribution (*Forestry / Early Succession*, *Agricultural Conversion*, *Urban & Infrastructure*, *Hydrologic / Wetland Shift*).
- **Spatial & PyGuidos MSPA Panels**: On-demand 30 m forest-change and 7-class MSPA morphology maps for any 2–5 years across 1985–2024, with PNG export.
- **Live PyLandStats & SciPy Pipeline**: Runs the full `metrics.py` landscape-ecology engine (patch count, mean patch area, largest patch index, edge density, and 30/60/90 m core sensitivity) directly on your drawn circle, with CSV export.

## Prerequisites

- **Python 3.11 or 3.12** (recommended so `rasterio` and `pylandstats` install pre-built wheels without compiling GDAL from source).
- A **Google Cloud Project** registered for [Google Earth Engine](https://earthengine.google.com/).

## Quick Start

### macOS / Linux

```bash
cd indiana-forest-intelligence
./scripts/setup_mac_linux.sh
source .venv/bin/activate
earthengine authenticate
streamlit run dashboard.py
```

### Windows (PowerShell)

```powershell
cd indiana-forest-intelligence
.\scripts\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
earthengine authenticate
streamlit run dashboard.py
```

Once the dashboard opens at `http://localhost:8501`, enter your **Google Earth Engine Project ID** in the left sidebar (or set `export GEE_PROJECT_ID="your-project-id"` before launching).

## Optional: Batch CLI Pipeline

To run automated multi-point sampling across Indiana from the command line:

1. Set `projectName` in `config.py` (or export `GEE_PROJECT_ID`).
2. Adjust sampling parameters (`pointCount`, `samplingType`, `startYear`, `endYear`) in `config.py`.
3. Run:

```bash
python main.py
```

Outputs are written automatically to `indiana_frag_output/`.

## Repository Structure

```text
indiana-forest-intelligence/
├── dashboard.py              # Single-page Streamlit application
├── config.py                 # Shared configuration for CLI batch pipeline
├── main.py                   # Optional batch CLI runner
├── gee.py                    # Earth Engine sampling & raster export helpers
├── metrics.py                # PyLandStats & SciPy fragmentation metrics
├── requirements.txt          # Python dependencies
├── .gitignore
├── README.md
└── scripts/
    ├── setup_mac_linux.sh    # Automated macOS/Linux environment setup
    └── setup_windows.ps1     # Automated Windows PowerShell setup
```

## Deploy Publicly on Streamlit Community Cloud

To share a public link that anyone can use without their own Earth Engine account:

1. **Create a Google Cloud Service Account**:
   - Open your Earth Engine-registered project in [Google Cloud Console](https://console.cloud.google.com/iam-admin/serviceaccounts).
   - Click **Create Service Account**, grant it the **Earth Engine Resource Viewer** (or **Editor**) role, then open the account → **Keys → Add Key → Create new key → JSON** to download the `.json` key file.
2. **Push this repository to GitHub** (do **not** commit the downloaded `.json` key file — `.gitignore` already excludes it).
3. **Deploy on [share.streamlit.io](https://share.streamlit.io/)**:
   - Click **Create app → Yup, I have an app**, select your repo/branch, and set **Main file path** to `dashboard.py`.
   - Click **Advanced settings**, confirm **Python 3.12**, and paste your credentials into **Secrets** using the format in `.streamlit/secrets.toml.example`.
   - Click **Deploy**.
4. **Share the link**: If your repo is public, the app is public by default; for a private repo, click **Share → Make this app public**.
