import time
import ee
import geemap
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from config import (projectName, years, pointCount, seed, samplingType,
                    yearInitialization, oversample, bufferRadius,
                    distanceBetweenPoints, contextBuffer, NLCDDATA,
                    forestClasses, nlcdNoData, noData, FOREST, NONFOREST,
                    retries, timeout)
                    
nlcd = None
indiana = None
native = None
transformation = None
pixelSize = None
imageStack = None


def setup():
    global nlcd, indiana, native, transformation, pixelSize, imageStack

    ee.Initialize(project=projectName)

    #collection of state and nlcd
    allStates = ee.FeatureCollection("TIGER/2018/States")
    indianaOnly = allStates.filter(ee.Filter.eq("STATEFP", "18"))
    indiana = indianaOnly.geometry()
    nlcd = ee.ImageCollection(NLCDDATA)

    firstImage = nlcd.first()
    tempProjection = firstImage.projection().getInfo()
    if tempProjection.get("crs"):
        native = tempProjection.get("crs")
    else:
        native = tempProjection.get("wkt")
    transformation = tempProjection["transform"]
    pixelWidth = float(transformation[0])
    pixelSize = abs(pixelWidth)

    #checks missing years and raises errors
    yearsInData = available_years()
    missingYears = []
    for y in years:
        if y not in yearsInData:
            missingYears.append(y)

    if len(missingYears) > 0:
        if len(yearsInData) > 0:
            message = (f"years not in {NLCDDATA} are {missingYears}; avaliable years are in {yearsInData}")
        else:
            message = f"No dated images found in {NLCDDATA}"
        raise RuntimeError(message)

    yearImageList = []
    for y in years:
        yearImageList.append(binaryImage(y))
    imageStack = ee.Image.cat(yearImageList)


#checks years in dataset and sorts them
def available_years():
    unixDates = nlcd.aggregate_array("system:time_start").getInfo()

    years_found = set()

    for date_ms in unixDates:
        if date_ms is None:
            continue
        date = pd.Timestamp(date_ms, unit="ms")
        year = date.year
        years_found.add(year)

    years_list = sorted(years_found)
    return years_list


#classification logic for forest and nonforest
def binaryImage(year):
    yearImages = nlcd.filter(ee.Filter.calendarRange(year, year, "year"))
    oneImage = yearImages.mosaic()
    land = oneImage.select([0])

    notNlcdNoData = land.neq(nlcdNoData)
    notZero = land.neq(0)
    valid = notNlcdNoData.And(notZero)

    newValues = []
    for forestClass in forestClasses:
        newValues.append(FOREST)

    simplified = land.remap(forestClasses, newValues, NONFOREST)
    simplified = simplified.updateMask(valid)
    simplified = simplified.unmask(noData)
    simplified = simplified.rename("y" + str(year))
    simplified = simplified.toByte()
    return simplified


def sample_points():
    n_candidates = pointCount * oversample
    if samplingType == "forest":
        img = binaryImage(yearInitialization).rename("class")
        fc = img.stratifiedSample(
            numPoints=0,
            classBand="class",
            region=indiana,
            scale=pixelSize,
            seed=seed,
            classValues=[FOREST],
            classPoints=[n_candidates],
            geometries=True,
            tileScale=8,
        )
    elif samplingType == "random":
        fc = ee.FeatureCollection.randomPoints(
            region=indiana,
            points=n_candidates,
            seed=seed,
        )
    else:
        raise ValueError("samplingType must be 'forest' or 'random'")

    candidateInfo = fc.getInfo()
    coords = []
    for feature in candidateInfo["features"]:
        lonLat = feature["geometry"]["coordinates"]
        coords.append(lonLat)

    to_m = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    rng = np.random.default_rng(seed)
    randomOrder = rng.permutation(len(coords))

    kept = []
    kept_xy = []

    for i in randomOrder:
        lon = coords[i][0]
        lat = coords[i][1]
        x, y = to_m.transform(lon, lat)

        # check if this point is far enough from all previously kept points
        farEnough = True
        for keptPoint in kept_xy:
            a = keptPoint[0]
            b = keptPoint[1]
            distanceSquared = (x - a) ** 2 + (y - b) ** 2
            if distanceSquared < distanceBetweenPoints ** 2:
                farEnough = False
                break

        if farEnough:
            kept.append((lon, lat))
            kept_xy.append((x, y))
        if len(kept) == pointCount:
            break

    kept.sort()

    plotIds = []
    longitudes = []
    latitudes = []
    plotNumber = 1
    for point in kept:
        plotIds.append(plotNumber)
        longitudes.append(point[0])
        latitudes.append(point[1])
        plotNumber = plotNumber + 1

    table = pd.DataFrame()
    table["plot_id"] = plotIds
    table["longitude"] = longitudes
    table["latitude"] = latitudes
    return table


def validate_raster(path):
    with rasterio.open(path) as src:
        if src.crs is None:
            raise RuntimeError("raster has no CRS")
        if src.count != len(years):
            raise RuntimeError(f"expected {len(years)} bands, got {src.count}")

        pixelWidth = abs(float(src.res[0]))
        pixelHeight = abs(float(src.res[1]))
        widthOk = abs(pixelWidth - pixelSize) <= 0.5
        heightOk = abs(pixelHeight - pixelSize) <= 0.5
        if not (widthOk and heightOk):
            raise RuntimeError(f"unexpected resolution {(pixelWidth, pixelHeight)}")

        src.read(1)


def downloadplots(lon, lat, path):
    centrePoint = ee.Geometry.Point([lon, lat])
    downloadRadius = bufferRadius + contextBuffer
    circleAroundPoint = centrePoint.buffer(downloadRadius)
    region = circleAroundPoint.bounds()

    tempF = path.with_suffix(".part.tif")
    lastExecution = None

    for attempt in range(1, retries + 1):
        tempF.unlink(missing_ok=True)
        try:
            geemap.ee_export_image(
                imageStack,
                filename=str(tempF),
                crs=native,
                crs_transform=transformation,
                region=region,
                file_per_band=False,
                verbose=False,
                timeout=timeout,
            )

            fileMissing = not tempF.exists()
            if fileMissing:
                raise RuntimeError("download produced no file")
            fileEmpty = tempF.stat().st_size == 0
            if fileEmpty:
                raise RuntimeError("download produced no file")

            validate_raster(tempF)
            tempF.replace(path)
            return

        except Exception as exc:
            lastExecution = exc
            wait = 5 * 2 ** (attempt - 1)
            if wait > 60:
                wait = 60
            print(f"  download attempt {attempt}/{retries} failed: "
                  f"{exc}; retrying in {wait}s", flush=True)
            time.sleep(wait)

    tempF.unlink(missing_ok=True)
    raise RuntimeError(f"download failed after {retries} tries") from lastExecution