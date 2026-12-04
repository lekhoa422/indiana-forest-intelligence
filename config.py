import os
import hashlib
import json
from pathlib import Path


#parameters
folder = "indiana_frag_output" #this is *MY* folder name. Change it to your folder name
projectName = os.environ.get("GEE_PROJECT_ID", "YOUR_GEE_PROJECT_ID")  # Set your Google Cloud Earth Engine Project ID

startYear = 1985
endYear = 2024    # includes the year
years = []
for year in range(startYear, endYear + 1):
    years.append(year)

pointCount = 10 # How many points you want to sample
seed = 42 # What set of points that it will use. if you use 42, and don't change anything it'll just produce same data. But for example if i used 41, it would produce a different set of points.
samplingType = "random" # Random samplingType or Forest samplingType. "random" or "forest"
yearInitialization = years[0]
oversample = 5 #Samples 5 extra points, so if points overlap one another, so within that 2 km buffer zone, then it will use another point

bufferRadius = 1000 #It's in meters. So 1km meter
distanceBetweenPoints = 2 * bufferRadius #minimum distance between plot centres, so buffers dont overlap
edgeDepth = (1, 2, 3)  #core area edge depths in pixels: 30,60,90 meters
contextBuffer = 1000   #meters. extra ring downloaded around the 1 km buffer
connectivity = 4  # 4-way or 8-way. write down 4 for 4-way and 8 for 8-way.

 #NLCD rules
NLCDDATA = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"
forestClasses = [41, 42, 43, 90]  #NLCD classifications
nlcdNoData = 250  # means theres no data in the dataset
noData = 0  # values in our forest map
FOREST = 1
NONFOREST = 2

#saves locally
WORKDIR = Path(folder) #this is *MY* folder name. I'm using a folder on desktop with a subset folder called indiana_frag_output
keepRasterData = False

#Rate limits and timeout fail safe, don't need it but yeah.
retries = 3
timeout = 600

#names variables and names files based on settings
def config_id():
    cfg = {}
    cfg["asset"] = NLCDDATA
    cfg["forest"] = forestClasses
    cfg["buffer"] = bufferRadius
    cfg["contextBuffer"] = contextBuffer
    cfg["depths"] = list(edgeDepth)
    cfg["connectivity"] = connectivity

    settingsText = json.dumps(cfg, sort_keys=True)
    settingsBytes = settingsText.encode()
    hashObject = hashlib.sha1(settingsBytes)
    fullCode = hashObject.hexdigest()
    shortCode = fullCode[:8]
    return shortCode


CONFIG = config_id()
RASTER_DIR = WORKDIR / "raster_downloads"

pointsFileName = ("points_" + samplingType
                  + "_n" + str(pointCount)
                  + "_seed" + str(seed)
                  + "_min" + str(distanceBetweenPoints) + "m"
                  + "_base" + str(yearInitialization)
                  + ".csv")
pointsFile = WORKDIR / pointsFileName
resultsFile = WORKDIR / ("fragmentation_metrics_" + CONFIG + ".csv")
failureFile = WORKDIR / ("failures_" + CONFIG + ".csv")