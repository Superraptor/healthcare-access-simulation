# Datasets

These datasets should go into a `./data` subfolder unless indicated otherwise.

1. https://www.mta.info/developers

Click on "Regular GTFS" to download `gtfs_subway.zip`. This file represents the "normal" subway schedule and does not include most temporary service changes, though some long term service changes may be included. It is typically updated a few times a year. Put `gtfs_subway.zip` into `./data`. This needs to be rewritten, but also move `transfers.txt` into `./data` directly.

Downloaded 18 June 2026.

2. https://data.ny.gov/Transportation/MTA-Subway-Stations-and-Complexes/5f5g-n3cz/about_data

Download `MTA_Subway_Stations_and_Complexes_20260618.csv` and put it into `./data`.

Downloaded 18 June 2026. Updated June 18, 2026.

3. https://health.data.ny.gov/Health/Health-Facility-Certification-Information/2g9y-7kqm/about_data

Downloaded 18 June 2026. Updated May 8, 2026.

"Medical Services - Primary Care"

This file, unfortunately, contains no addresses; there were 579 facilities in the five boroughs of NYC, so we searched for all of them using the Nominatim API (https://operations.osmfoundation.org/policies/nominatim/) and then output those into a file that was then manually reviewed. This original Nominatim search took place on 19 June 2026. Manual review consisted of searching for each facility via Google Maps and either confirming or removing the Nominatim tag or adding a brand new manual tag from Google Maps. UPDATE: This... did not work so well, capturing only about 15% of the facilities. Instead we are pivoting to match with the NPI downloadable files, see (6).

4. https://data.cityofnewyork.us/City-Government/Borough-Boundaries/gthc-hcne/about_data

Download `Borough_Boundaries_20260618.geojson` and put it into `./data`.

Downloaded 18 June 2026. Updated 26 May 2026.

5. https://data.cityofnewyork.us/City-Government/2020-Census-Blocks/wmsu-5muw/about_data

Download `2020_Census_Blocks_20260618.geojson` and put it into `./data`.

Downloaded 18 June 2026. Updated 26 May 2026.

6. https://download.cms.gov/nppes/NPI_Files.html

Download `NPPES_Data_Dissemination_June_2026_V2.zip` and put it into `./data`.

Downloaded 19 June 2026. Updated 8 June 2026.

7. https://www.kaggle.com/datasets/muonneutrino/new-york-city-census-data

We did not end up using this dataset.

Downloaded 20 June 2026. 

8. https://www.nyc.gov/content/planning/pages/resources/datasets/decennial-census

Download `nyc-decennialcensusdata_2010_2020_census-blocks_v2.xlsx` and put it into `./data`.

Downloaded 20 June 2026.