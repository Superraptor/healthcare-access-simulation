# Mind the Elevator Gap: NYC Subway Accessibility & Healthcare Access Simulation

Open-source Python pipeline and browser-runnable guided lab for exploring how Americans with Disabilities Act (ADA) subway accessibility affects modeled access to primary care providers (PCPs) and obstetrics and gynecology (OB/GYN) providers across New York City.

Developed by researchers in the **Institute for Health Equity Research (IHER)** and **Department of Population Health Science and Policy**, Icahn School of Medicine at Mount Sinai (Clair Kronk, Andrew Maroko, and Ju-Hsin Chen).

[![Open Guided Lab In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Superraptor/healthcare-access-simulation/blob/main/tutorial/Mind_the_Elevator_Gap_Guided_Lab.ipynb)

> **Study Methods vs. Open-Source Guided Lab:** The companion manuscript (*"Mind the Elevator Gap: Accessible Transit and Racial and Ethnic Disparities in Primary and Specialty Care Access in New York City"*, under review) ran the full 10,000-origin NYC simulation in ArcGIS Pro 3.6 (linking NYC Open Data's LION street network with MTA GTFS schedules and World Geocoder) and R (`readr`, `dplyr`). Because ArcGIS Pro is commercial software and citywide street-network solving is computationally intensive, this repository provides two 100% free, open-source Python options:
> 1. **Quick Guided Lab (`tutorial/`):** A lightweight Jupyter/Colab notebook backed by ~330 KB of precompiled June 2026 NYC CSV extracts—runs in seconds with zero paid licenses or large downloads.
> 2. **Full Open-Source Pipeline (root `.py` scripts):** Reproducible Python scripts using `OSMnx`, `NetworkX`, `Partridge`, and `GeoPandas` on OpenStreetMap pedestrian networks and MTA GTFS feeds.

---

## Quick-Start Guided Lab (NYC Open Data Week / School of Data)

Want to visualize NYC's subway elevator gap and test "what-if" scenarios in under 20 minutes?

- **In your browser (zero install):** Click the **Open in Colab** badge above, or open [`tutorial/Mind_the_Elevator_Gap_Guided_Lab.ipynb`](tutorial/Mind_the_Elevator_Gap_Guided_Lab.ipynb).
- **Locally:**
  ```bash
  pip install pandas numpy matplotlib jupyter folium
  jupyter notebook tutorial/Mind_the_Elevator_Gap_Guided_Lab.ipynb
  ```

The guided lab uses five precompiled lightweight datasets in `tutorial/data/` (~330 KB total) to:
1. Map all **445 MTA subway station complexes** by ADA status (`0` = none, `1` = full, `2` = partial/one-directional elevators).
2. Compare unrestricted vs. ADA-restricted 30- and 45-minute provider reach across **100 population-weighted NYC census-block origins** simulated with our open-source Python pipeline.
3. Visualize full **10,000-origin racial and ethnic choice-set disparities** (PCPs vs. OB/GYNs).
4. Run three instant interactive experiments: **walk-time sensitivity** (5–20 min), **borough-level equity-first elevator retrofit rankings**, and **simulated elevator outages**.

---

## Key Study Findings (June 2026 Data, 10,000 Simulated NYC Origins)

Comparing walking-plus-subway travel (capped at ≤20 minutes of walking on a typical Tuesday at 12:00 PM) under the **unrestricted** subway network versus an **ADA-restricted** network (requiring accessible stations for boarding, transfers, and alighting):

- **Primary Care Providers (`n = 3,314`):** Mean 45-minute reachable providers fell from **612 to 100**, while access to a ≥10-PCP choice set declined modestly across all racial and ethnic groups (**−3.8 to −5.0 percentage points**; citywide **88.4% → 83.8%**).
- **OB/GYN Providers (`n = 626`):** Mean 45-minute reachable providers fell from **146 to 27**, and citywide access to a ≥10-OB/GYN choice set dropped from **78.7% to 31.8%**.
- **Racial & Ethnic Disparities (≥10-OB/GYN Choice Set):** Restricting travel to ADA-accessible stations more than doubled the gap between the highest- and lowest-access groups (**7.8 → 17.4 percentage points**). Non-Hispanic Black (**80.5% → 25.3%**; −55.2 pp, 68.5% relative loss) and Hispanic/Latino (**77.9% → 24.2%**; −53.7 pp, 69.0% relative loss) residents lost more than two-thirds of baseline access, compared with non-Hispanic White residents (**81.2% → 41.6%**; −39.6 pp, 48.8% relative loss).

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `tutorial/Mind_the_Elevator_Gap_Guided_Lab.ipynb` | Browser-ready (Google Colab / Jupyter) 20-minute guided lab visualizing NYC elevator gaps, population-level disparities, and fast "what-if" experiments. |
| `tutorial/data/` | Precompiled lightweight CSV extracts (~330 KB total) from June 2026 MTA, CMS NPPES, and simulation outputs so the guided lab runs instantly without large downloads. |
| `geocoding_script.py` | Extracts NY primary care (`--specialty pcp`) or OB/GYN (`--specialty obgyn`) organizational addresses from the CMS NPPES ZIP and geocodes them conservatively via Nominatim with checkpoint caching. |
| `nyc_filter.py` | Filters any latitude/longitude CSV to points falling within NYC borough boundaries. |
| `walk_network.py` | Downloads (once) and caches the OpenStreetMap pedestrian street network for NYC via `osmnx`, snaps coordinates to street nodes, and computes cached shortest-path walk-time matrices using `scipy.sparse.csgraph`. |
| `healthcare_access_simulation.py` | Runs the population-weighted census-block origin simulation comparing standard vs. elevator-dependent (ADA-only) subway + walking travel times, provider counts (15/30/45 min), and demographic summaries. |
| `diagnose_walk_network.py` | Standalone sanity-check script verifying walk-network edge weights and known NYC benchmarks (e.g., Times Square → Grand Central ≈ 10 min). |
| `requirements.txt` | Python package dependencies. |

---

## Public Datasets (Full Pipeline & Study)

To run the full Python simulation from raw data, download the following public datasets into `./data/` (large raw data and generated outputs are gitignored; the guided lab in `tutorial/` already includes precompiled lightweight extracts):

1. **NYC Open Data — Borough Boundaries** — https://data.cityofnewyork.us/City-Government/Borough-Boundaries/gthc-hcne/about_data  
   Export as GeoJSON to `./data/Borough_Boundaries_20260618.geojson` (updated May 26, 2026; accessed June 18, 2026).
2. **NYC Open Data — 2020 Census Blocks** — https://data.cityofnewyork.us/City-Government/2020-Census-Blocks/wmsu-5muw/about_data  
   Export as GeoJSON to `./data/2020_Census_Blocks_20260618.geojson` (updated May 26, 2026; accessed June 18, 2026).
3. **NYC Open Data — LION Single Line Street Base Map** — https://data.cityofnewyork.us/City-Government/LION/2v4z-66xt/about_data  
   Used to connect pedestrian streets to public transit schedules in the companion GIS study (the open-source Python pipeline uses OpenStreetMap via `osmnx` as a free, automated alternative).
4. **NYC Department of City Planning — 2020 Decennial Census Data by Census Block** — https://www.nyc.gov/content/planning/pages/resources/datasets/decennial-census  
   Place `nyc-decennialcensusdata_2010_2020_census-blocks_v2.xlsx` in `./data/` (accessed June 20, 2026).
5. **MTA Regular Subway GTFS Schedules** — https://www.mta.info/developers  
   Download **Regular GTFS** (`gtfs_subway.zip`) into `./data/` and extract `transfers.txt` directly into `./data/transfers.txt` (accessed June 18, 2026).
6. **NY State Open Data — MTA Subway Stations and Complexes (ADA Status)** — https://data.ny.gov/Transportation/MTA-Subway-Stations-and-Complexes/5f5g-n3cz/about_data  
   Export as CSV to `./data/MTA_Subway_Stations_and_Complexes_20260618.csv` (updated & accessed June 18, 2026).
7. **CMS National Plan and Provider Enumeration System (NPPES) Data Dissemination Files** — https://download.cms.gov/nppes/NPI_Files.html  
   Place `NPPES_Data_Dissemination_June_2026_V2.zip` in `./data/` (updated June 8, 2026; accessed June 19, 2026).

> **Open-Data Lesson Learned (Why NPPES Instead of NYS Health Facility Certification):** We initially evaluated NY State's [Health Facility Certification Information](https://health.data.ny.gov/Health/Health-Facility-Certification-Information/2g9y-7kqm/about_data) dataset (579 NYC primary care records), which lacks street addresses; name-based Nominatim lookups matched only ~15% of facilities even after manual review. Pivoting to CMS NPPES practice-location addresses enabled high-coverage geocoding across both primary care and specialty (OB/GYN) providers.

---

## Running the Full Python Pipeline (Optional)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract and geocode provider addresses from CMS NPPES (rate-limited via Nominatim)
python geocoding_script.py --specialty pcp
# Or for OB/GYN providers:
python geocoding_script.py --specialty obgyn

# 3. (Optional) Filter geocoded points strictly to NYC borough boundaries
python nyc_filter.py output/nppes_geocode_cache.csv --output output/pcp_in_nyc.csv

# 4. (Optional) Sanity-check the OpenStreetMap pedestrian network
python diagnose_walk_network.py

# 5. Run the accessibility simulation (adjust N_SIMULATIONS inside the script as needed)
python healthcare_access_simulation.py
```

Outputs are written to `./output/` (`simulation_results.csv`, `borough_summary_results.csv`, and stratified tables in `./output/summaries/`).

---

## Acknowledgments

Work by Clair Kronk and Ju-Hsin Chen on the underlying study was supported in part by NIH/NCI U54CA267776.
