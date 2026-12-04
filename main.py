from time import perf_counter
import pandas as pd
import gee
from config import (years, bufferRadius, connectivity, keepRasterData,
                    CONFIG, RASTER_DIR, pointsFile, resultsFile, failureFile)
from metrics import drawCircle


#CSV OUTPUT LOGIC
def append_rows(file, rows):
    table = pd.DataFrame(rows)
    if file.exists():
        writeHeader = False
    else:
        writeHeader = True
    table.to_csv(file, mode="a", index=False, header=writeHeader)


def log_failure(plot_id, stage, exc):
    print(f"  FAILED plot {plot_id} ({stage}): {exc}", flush=True)

    failure = {}
    failure["config_id"] = CONFIG
    failure["plot_id"] = plot_id
    failure["stage"] = stage
    failure["error"] = str(exc)
    failure["time"] = pd.Timestamp.now().isoformat(timespec="seconds")

    append_rows(failureFile, [failure])


RASTER_DIR.mkdir(parents=True, exist_ok=True)
gee.setup()

points = gee.sample_points()
points.to_csv(pointsFile, index=False)

resultsFile.unlink(missing_ok=True)
failureFile.unlink(missing_ok=True)

start_all = perf_counter()
n_new = 0
for row in points.itertuples(index=False):
    plot_id = int(row.plot_id)
    lon = float(row.longitude)
    lat = float(row.latitude)

    print(f"Plot {plot_id}: {len(years)} year(s) to process", flush=True)
    rasterName = f"plot_{plot_id:03d}_{years[0]}-{years[-1]}_{CONFIG}.tif"
    path = RASTER_DIR / rasterName

    t0 = perf_counter()
    if not path.exists():
        try:
            gee.downloadplots(lon, lat, path)
        except Exception as exc:
            log_failure(plot_id, "download", exc)
            continue
    download_s = round(perf_counter() - t0, 2)

    try:
        results = drawCircle(path, lon, lat, years)
    except Exception as exc:
        log_failure(plot_id, "metrics", exc)
        continue

    rasterSize = path.stat().st_size
    rows = []
    for year, m in results:
        row_out = {}
        row_out["config_id"] = CONFIG
        row_out["plot_id"] = plot_id
        row_out["year"] = year
        row_out["longitude"] = lon
        row_out["latitude"] = lat
        row_out["bufferRadius_m"] = bufferRadius
        row_out["connectivity"] = connectivity
        for metricName in m:
            row_out[metricName] = m[metricName]
        row_out["download_seconds"] = download_s
        row_out["raster_file_bytes"] = rasterSize
        rows.append(row_out)

    append_rows(resultsFile, rows)
    n_new = n_new + len(rows)

    if not keepRasterData:
        path.unlink(missing_ok=True)

print(f"\nAdded {n_new} plot-year rows to {resultsFile}")
if failureFile.exists():
    print(f"Some plots failed; see {failureFile} (rerun to retry them).")
print(f"Total elapsed seconds: {perf_counter() - start_all:.1f}")