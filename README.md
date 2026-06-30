# Datasets

1. https://www.mta.info/developers

This file represents the "normal" subway schedule and does not include most temporary service changes, though some long term service changes may be included. It is typically updated a few times a year. (Added in transfers.txt)

Downloaded 18 June 2026.

2. https://data.ny.gov/Transportation/MTA-Subway-Stations-and-Complexes/5f5g-n3cz/about_data

Downloaded 18 June 2026. Updated June 18, 2026.

3. https://health.data.ny.gov/Health/Health-Facility-Certification-Information/2g9y-7kqm/about_data

Downloaded 18 June 2026. Updated May 8, 2026.

"Medical Services - Primary Care"

This file, unfortunately, contains no addresses; there were 579 facilities in the five boroughs of NYC, so we searched for all of them using the Nominatim API (https://operations.osmfoundation.org/policies/nominatim/) and then output those into a file that was then manually reviewed. This original Nominatim search took place on 19 June 2026. Manual review consisted of searching for each facility via Google Maps and either confirming or removing the Nominatim tag or adding a brand new manual tag from Google Maps. UPDATE: This... did not work so well, capturing only about 15% of the facilities. Instead we are pivoting to match with the NPI downloadable files, see (6).

4. https://data.cityofnewyork.us/City-Government/Borough-Boundaries/gthc-hcne/about_data

Downloaded 18 June 2026. Updated 26 May 2026.

5. https://data.cityofnewyork.us/City-Government/2020-Census-Blocks/wmsu-5muw/about_data

Downloaded 18 June 2026. Updated 26 May 2026.

(Need population data for the simulation?)

6. https://download.cms.gov/nppes/NPI_Files.html

Downloaded 19 June 2026. Updated 8 June 2026.

7. https://www.kaggle.com/datasets/muonneutrino/new-york-city-census-data

Downloaded 20 June 2026. 

8. https://www.nyc.gov/content/planning/pages/resources/datasets/decennial-census

Downloaded 20 June 2026.