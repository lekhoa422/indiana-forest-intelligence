#contains edgelength, metric calculation of core area, and draws the circle 
#streamlit for satelitte, search up kernels for edge. convert rasters into vectors and calculate perimeters
from time import perf_counter
import numpy as np
import pylandstats as pls
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from scipy import ndimage
from shapely.geometry import Point, box, mapping
from config import (years, bufferRadius, edgeDepth, connectivity,
                    noData, FOREST, NONFOREST)


if connectivity == 4:
    STRUCT = ndimage.generate_binary_structure(2, 1)
else:
    STRUCT = ndimage.generate_binary_structure(2, 2)


def edgeLength(forest, nonforest, inside, res):
    rx = res[0]
    ry = res[1]
    f_in = forest & inside

    # checking if horizontal neighbours share a vertical side
    forestLeftColumns = f_in[:, :-1]
    nonforestRightColumns = nonforest[:, 1:]
    forestThenNonforest = (forestLeftColumns & nonforestRightColumns).sum()

    nonforestLeftColumns = nonforest[:, :-1]
    forestRightColumns = f_in[:, 1:]
    nonforestThenForest = (nonforestLeftColumns & forestRightColumns).sum()

    h = forestThenNonforest + nonforestThenForest

    # checking if vertical neighbours share a horizontal side
    forestTopRows = f_in[:-1, :]
    nonforestBottomRows = nonforest[1:, :]
    forestAboveNonforest = (forestTopRows & nonforestBottomRows).sum()

    nonforestTopRows = nonforest[:-1, :]
    forestBottomRows = f_in[1:, :]
    nonforestAboveForest = (nonforestTopRows & forestBottomRows).sum()

    v = forestAboveNonforest + nonforestAboveForest

    totalEdge = h * ry + v * rx
    return float(totalEdge)


def calculateMetrics(full, inside, crop, res):
    cell_ha = res[0] * res[1] / 10_000
    forest = full == FOREST
    nonforest = full == NONFOREST
    noDataMask = full == noData

    hasData = ~noDataMask
    valid_in = inside & hasData
    if not valid_in.any():
        raise RuntimeError("no valid NLCD cells inside buffer")

    validPixelCount = valid_in.sum()
    landscape_ha = float(validPixelCount * cell_ha)

    forest_in = forest & inside
    forestPixelCount = forest_in.sum()
    forest_ha = float(forestPixelCount * cell_ha)

    out = {}
    out["landscape_area_ha"] = landscape_ha
    out["forest_area_ha"] = forest_ha
    out["forest_pct"] = forest_ha / landscape_ha * 100

    if forest_ha == 0:
        out["num_patches"] = 0
        out["mean_patch_area_ha"] = np.nan
        out["largest_patch_index"] = 0.0
        out["edge_density_m_ha"] = 0.0
        for d in edgeDepth:
            out["core_area_ha_d" + str(d)] = 0.0
            out["num_core_areas_d" + str(d)] = 0
            out["core_pct_d" + str(d)] = np.nan
        return out

    #patch metrics using pylandstats
    circleOnly = np.where(inside, full, noData)
    circleOnly = circleOnly.astype(np.uint8)
    clipped = circleOnly[crop]

    ls = pls.Landscape(clipped, res=res, nodata=noData,
                       neighborhood_rule=str(connectivity))
    n_patches = int(ls.number_of_patches(class_val=FOREST))
    out["num_patches"] = n_patches

    if n_patches > 0:
        out["mean_patch_area_ha"] = forest_ha / n_patches
    else:
        out["mean_patch_area_ha"] = np.nan

    out["largest_patch_index"] = float(ls.largest_patch_index(class_val=FOREST))

    #edge and core metrics using scipy
    edgeMeters = edgeLength(forest, nonforest, inside, res)
    out["edge_density_m_ha"] = edgeMeters / landscape_ha

    for d in edgeDepth:
        forestOrNoData = forest | noDataMask
        shrunk = ndimage.binary_erosion(forestOrNoData, STRUCT,
                                        iterations=d, border_value=1)
        core = shrunk & forest
        core_in = core & inside

        corePixelCount = core_in.sum()
        core_ha = float(corePixelCount * cell_ha)

        labeledCores, coreAreaCount = ndimage.label(core_in, STRUCT)

        out["core_area_ha_d" + str(d)] = core_ha
        out["num_core_areas_d" + str(d)] = int(coreAreaCount)
        out["core_pct_d" + str(d)] = core_ha / forest_ha * 100
    return out


def drawCircle(path, lon, lat, pendingYears):
    with rasterio.open(path) as src:
        res = (abs(float(src.res[0])), abs(float(src.res[1])))
        pixelSize = res[0]

        to_src = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x, y = to_src.transform(lon, lat)
        centre = Point(x, y)
        circle = centre.buffer(bufferRadius, quad_segs=64)

        neededRadius = bufferRadius + (max(edgeDepth) + 1) * pixelSize
        needed = centre.buffer(neededRadius)
        rasterOutline = box(src.bounds[0], src.bounds[1], src.bounds[2], src.bounds[3])
        if not rasterOutline.contains(needed):
            raise RuntimeError("downloaded window does not cover buffer + "
                               "edge depth; increase contextBuffer")

        inside = geometry_mask([mapping(circle)],
                               out_shape=(src.height, src.width),
                               transform=src.transform,
                               invert=True)

        insideRows, insideCols = np.nonzero(inside)
        firstRow = insideRows.min()
        lastRow = insideRows.max()
        firstCol = insideCols.min()
        lastCol = insideCols.max()
        crop = (slice(firstRow, lastRow + 1), slice(firstCol, lastCol + 1))

        descriptions = src.descriptions
        results = []
        for year in pendingYears:
            band = years.index(year) + 1
            desc = descriptions[band - 1]
            if desc and desc != "y" + str(year):
                raise RuntimeError(f"band {band} is {desc}, expected y{year}")

            t0 = perf_counter()
            yearPixels = src.read(band)
            m = calculateMetrics(yearPixels, inside, crop, res)
            m["local_compute_seconds"] = round(perf_counter() - t0, 3)
            results.append((year, m))
    return results