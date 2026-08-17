"""
Healthcare accessibility simulation in NYC.

Compares:
1. Standard subway users (any station, walking via OSM pedestrian network)
2. Elevator-dependent subway users (ADA==1 stations only, with the constraint
   that ALL intermediate transfer stations and the alighting station must also
   be fully accessible)

Travel time model
-----------------
For each origin → PCP pair, both cohorts take the minimum of:

  (a) Walk to nearest station  +  subway travel  +  walk from alighting station
  (b) Walk directly to PCP (no subway)

Walking times in (a) and (b) are computed on the OSM pedestrian network
(via walk_network.py) rather than straight-line Euclidean distance, giving
realistic block-level walk times that account for the street grid, parks,
and bodies of water.

Accessible routing constraint
------------------------------
An elevator-dependent rider must:
  1. Board at an accessible station on the same subway component as their
     nearest standard station (prevents cross-component comparisons).
  2. Travel only through accessible intermediate stations.
  3. Alight at an accessible station nearest to the PCP.

A second subway graph (G_accessible) enforces constraints 2–3 by containing
only accessible nodes; Dijkstra on G_accessible naturally finds the
shortest path that never touches an inaccessible station.

Walk network caching
---------------------
The OSM pedestrian graph is downloaded once and cached to
./data/nyc_walk_network.graphml.  See walk_network.py for rate-limiting
and server-etiquette details. Downloaded 9:38 AM EDT on 23 June 2026.

Outputs (written to OUTPUT_RESULTS)
-------------------------------------
- Travel time to nearest PCP for each simulated resident
- Number of PCPs reachable within 15, 30, and 45 minutes
- subway_service flag (False = origin is on a subway component with no
  through-service to the main network, e.g. Staten Island; both cohorts
  receive walk-only times and are equal)
- subway_accessible flag (False = no accessible station on the origin's
  component; elevator-dependent rider falls back to walk-only)
- Nearest PCP name and address for both cohorts
- Accessibility disparities broken down by race/ethnicity quartile
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import partridge as ptg
from scipy.spatial import cKDTree
from scipy.stats import f_oneway
from shapely.geometry import Point
from tqdm import tqdm

from walk_network import (
    load_or_build_walk_network,
    snap_points_to_network,
    walk_time_matrix,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Silence the pandas fillna downcasting FutureWarning — we handle types explicitly
pd.set_option("future.no_silent_downcasting", True)


##############################################################################
# PARAMETERS
##############################################################################

N_SIMULATIONS = 10000  # Increase to 10_000 for production runs

ACCESS_THRESHOLDS = [15, 30, 45]  # minutes

AVG_WALK_SPEED_M_PER_MIN = 80   # retained for reference; OSM network used instead
METERS_PER_DEGREE        = 111_320  # retained for reference only

MAX_BOARDING_WALK_MIN = 20 
MAX_DIRECT_WALK_MIN = 45

# Seed generated using Random.org on 22 June 2026, 2:03 PM EDT
RNG_SEED = 51

# Input paths
DATA_DIR            = Path("data")
GTFS_ZIP            = DATA_DIR / "gtfs_subway.zip"
ACCESSIBLE_STATIONS = DATA_DIR / "MTA_Subway_Stations_and_Complexes_20260618.csv"
NYC_BOUNDARY        = DATA_DIR / "Borough_Boundaries_20260618.geojson"
CENSUS_BLOCKS       = DATA_DIR / "2020_Census_Blocks_20260618.geojson"
POPULATION_FILE     = DATA_DIR / "nyc-decennialcensusdata_2010_2020_census-blocks_v2.xlsx"
import argparse as _argparse
_parser = _argparse.ArgumentParser(description="Healthcare accessibility simulation.")
_parser.add_argument("--providers", default=None,
                     help="Path to an alternate provider CSV (e.g. OBGYNs). "
                          "Columns needed: latitude/Y, longitude/X, address/USER_address.")
_args, _ = _parser.parse_known_args()
GEOCODE_CACHE = Path(_args.providers) if _args.providers else Path("output") / "nppes_geocode_cache.csv"

_provider_tag = Path(_args.providers).stem if _args.providers else "pcp"
OUTPUT_RESULTS = Path("output") / f"simulation_results_{_provider_tag}.csv"

RACE_COLS = [
    "hispanic",
    "white_nh",
    "black_nh",
    "asian_nh",
    "other_nh",
    "multiracial_nh",
]


##############################################################################
# GUARDRAIL: verify all required input files exist before doing any work
##############################################################################

REQUIRED_FILES = [
    GTFS_ZIP,
    ACCESSIBLE_STATIONS,
    NYC_BOUNDARY,
    CENSUS_BLOCKS,
    POPULATION_FILE,
    GEOCODE_CACHE,
]

missing = [str(p) for p in REQUIRED_FILES if not p.exists()]
if missing:
    raise FileNotFoundError(
        "The following required input files are missing:\n"
        + "\n".join(f"  {m}" for m in missing)
    )

OUTPUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


##############################################################################
# HELPER FUNCTIONS
##############################################################################

def load_population_blocks(population_file: Path, blocks_file: Path) -> gpd.GeoDataFrame:
    """
    Load census block geometries and join population/race data from the
    decennial census Excel file.  Returns only blocks with population > 0.
    """
    population = pd.read_excel(
        population_file,
        sheet_name="2020",
        dtype={"GeoID": str},
    )
    population = (
        population[["GeoID", "Pop1", "Hsp1", "WNH", "BNH", "ANH", "ONH", "TwoPlNH"]]
        .rename(columns={
            "GeoID":   "bctcb2020",
            "Pop1":    "population",
            "Hsp1":    "hispanic",
            "WNH":     "white_nh",
            "BNH":     "black_nh",
            "ANH":     "asian_nh",
            "ONH":     "other_nh",
            "TwoPlNH": "multiracial_nh",
        })
        .copy()
    )
    population["bctcb2020"] = population["bctcb2020"].astype(str).str.strip()
    population["population"] = pd.to_numeric(
        population["population"], errors="coerce"
    ).fillna(0)

    blocks = gpd.read_file(blocks_file)
    blocks["bctcb2020"] = blocks["bctcb2020"].astype(str).str.strip()
    blocks = blocks.merge(population, on="bctcb2020", how="left")
    blocks["population"] = blocks["population"].fillna(0)
    blocks = blocks[blocks["population"] > 0].copy()

    if blocks.empty:
        raise ValueError(
            "No census blocks remain after filtering for population > 0. "
            "Check that 'bctcb2020' keys match between the shapefile and Excel."
        )
    return blocks


def generate_population_weighted_points(
    blocks: gpd.GeoDataFrame,
    n_points: int,
    seed: int = RNG_SEED,
) -> gpd.GeoDataFrame:
    """
    Sample n_points random locations from within census block polygons,
    weighted by population.  Uses rejection sampling for non-convex polygons.
    """
    rng = np.random.default_rng(seed)
    probabilities = blocks["population"] / blocks["population"].sum()
    sampled = blocks.sample(
        n=n_points, replace=True, weights=probabilities, random_state=seed,
    )
    points = []
    for geom in tqdm(sampled.geometry, total=n_points, desc="Generating origins"):
        minx, miny, maxx, maxy = geom.bounds
        while True:
            candidate = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
            if geom.contains(candidate):
                points.append(candidate)
                break

    data = {col: sampled[col].values for col in ["bctcb2020", "boroname", "borocode", "population"] + RACE_COLS}
    data["geometry"] = points
    return gpd.GeoDataFrame(data, crs=blocks.crs)


def build_station_kdtree(stations: gpd.GeoDataFrame) -> cKDTree:
    """Build a KD-tree over station (lon, lat) coordinates for fast NN lookup."""
    coords = np.array([(g.x, g.y) for g in stations.geometry])
    return cKDTree(coords)


def assign_nearest_station(
    points: gpd.GeoDataFrame,
    stations: gpd.GeoDataFrame,
    tree: cKDTree,
) -> gpd.GeoDataFrame:
    """
    Assign each point its nearest station (by Euclidean degree-distance).
    Adds: nearest_station (stop_id), distance_deg.
    Walk times are computed later from the OSM network, not from distance_deg.
    """
    coords = np.array([(g.x, g.y) for g in points.geometry])
    dist, idx = tree.query(coords)
    result = points.copy()
    result["nearest_station"] = stations.iloc[idx]["stop_id"].values
    result["distance_deg"]    = dist
    return result


def assign_nearest_accessible_station_same_component(
    points: gpd.GeoDataFrame,
    accessible_stations: gpd.GeoDataFrame,
    component_lookup: dict,
) -> gpd.GeoDataFrame:
    """
    For each point, find the nearest accessible station that shares the same
    connected subway component as the point's already-assigned standard station.

    Points with no accessible station on their component get nearest_station=NaN
    (walk-only fallback will be used in the simulation loop).
    """
    result = points.copy()
    nearest_ids   = []
    nearest_dists = []

    acc_by_component: dict[int, gpd.GeoDataFrame] = {}
    for comp_id, grp in accessible_stations.groupby("component"):
        acc_by_component[int(comp_id)] = grp.reset_index(drop=True)

    for _, row in result.iterrows():
        comp = component_lookup.get(row["nearest_station"])
        if comp is None or comp not in acc_by_component:
            nearest_ids.append(np.nan)
            nearest_dists.append(np.nan)
            continue
        candidates = acc_by_component[comp]
        coords     = np.array([(g.x, g.y) for g in candidates.geometry])
        tree       = cKDTree(coords)
        dist, idx  = tree.query([row.geometry.x, row.geometry.y])
        nearest_ids.append(candidates.iloc[idx]["stop_id"])
        nearest_dists.append(dist)

    result["nearest_station"] = nearest_ids
    result["distance_deg"]    = nearest_dists
    return result


##############################################################################
# LOAD SPATIAL DATA
##############################################################################

logger.info("Loading spatial data...")

blocks   = load_population_blocks(POPULATION_FILE, CENSUS_BLOCKS)
boundary = gpd.read_file(NYC_BOUNDARY)
nyc_union = boundary.union_all()

blocks = blocks[blocks.intersects(nyc_union)].copy()
if blocks.empty:
    raise ValueError(
        "No census blocks intersect the NYC boundary. "
        "Check that both files use a compatible CRS."
    )

# Exclude Staten Island — the Staten Island Railway is a separate system
# not in the MTA subway GTFS, so SI origins have no subway option and
# produce walk-only results that are not comparable to the other boroughs.
# Origins are generated from the remaining four boroughs only.
EXCLUDED_BOROUGHS = {"Staten Island"}
if "boroname" in blocks.columns:
    n_before = len(blocks)
    blocks = blocks[~blocks["boroname"].isin(EXCLUDED_BOROUGHS)].copy()
    logger.info(
        "Excluded %d census blocks in %s (%d remaining).",
        n_before - len(blocks), EXCLUDED_BOROUGHS, len(blocks),
    )
    if blocks.empty:
        raise ValueError(
            "No census blocks remain after excluding boroughs. "
            "Check EXCLUDED_BOROUGHS and boroname column values."
        )
else:
    logger.warning(
        "No 'boroname' column found in census blocks — "
        "Staten Island exclusion skipped. Expect walk-only SI origins."
    )


##############################################################################
# OSM PEDESTRIAN WALK NETWORK
# Downloaded once and cached to ./data/nyc_walk_network.graphml.
##############################################################################

logger.info("Loading OSM pedestrian walk network...")
G_walk = load_or_build_walk_network(boundary, DATA_DIR)


##############################################################################
# LOAD PRIMARY CARE PROVIDERS
##############################################################################

logger.info("Loading primary care provider locations...")

pcp = pd.read_csv(GEOCODE_CACHE)

# Normalize column names to handle different export formats
if "Y" in pcp.columns and "latitude" not in pcp.columns:
    pcp = pcp.rename(columns={"Y": "latitude", "X": "longitude"})
if "USER_address" in pcp.columns and "address" not in pcp.columns:
    pcp = pcp.rename(columns={"USER_address": "address"})

# Filter to matched records only
if "status" in pcp.columns:
    pcp = pcp[pcp["status"] == "success"].copy()
elif "Status" in pcp.columns:
    pcp = pcp[pcp["Status"] == "M"].copy()   # ArcGIS match status: M = matched

pcp["latitude"]  = pd.to_numeric(pcp["latitude"],  errors="coerce")
pcp["longitude"] = pd.to_numeric(pcp["longitude"], errors="coerce")
pcp = pcp.dropna(subset=["latitude", "longitude"])

pcp = gpd.GeoDataFrame(
    pcp,
    geometry=gpd.points_from_xy(pcp["longitude"], pcp["latitude"]),
    crs="EPSG:4326",
)
pcp = gpd.sjoin(
    pcp, boundary[["geometry"]], predicate="within", how="inner",
).drop(columns="index_right")
pcp = pcp.drop_duplicates(subset=["longitude", "latitude"]).reset_index(drop=True)

if pcp.empty:
    raise ValueError(
        "No primary care providers remain after geocode filtering. "
        "Check the geocode cache at: " + str(GEOCODE_CACHE)
    )
logger.info("%d unique NYC primary care locations loaded.", len(pcp))

# Identify name and address columns from whatever the geocode cache provides.
def _find_col(df: pd.DataFrame, candidates: list) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None

PCP_NAME_COL  = _find_col(pcp, ["provider_name", "name", "organization_name", "npi_name", "entity_name", "full_name"])
PCP_ADDR_COL  = _find_col(pcp, ["address", "practice_address", "business_address", "provider_first_line_business_practice_location_address", "addr", "street_address"])
PCP_CITY_COL  = _find_col(pcp, ["city", "practice_city", "business_city", "provider_business_practice_location_address_city_name"])
PCP_STATE_COL = _find_col(pcp, ["state", "practice_state", "provider_business_practice_location_address_state_name"])

logger.info("  PCP name col: %s  |  address col: %s  |  city: %s  |  state: %s", PCP_NAME_COL, PCP_ADDR_COL, PCP_CITY_COL, PCP_STATE_COL)

def pcp_display_name(row: pd.Series) -> str:
    return str(row[PCP_NAME_COL]) if PCP_NAME_COL else "Unknown"

def pcp_display_address(row: pd.Series) -> str:
    parts = []
    if PCP_ADDR_COL  and pd.notna(row.get(PCP_ADDR_COL)):  parts.append(str(row[PCP_ADDR_COL]))
    if PCP_CITY_COL  and pd.notna(row.get(PCP_CITY_COL)):  parts.append(str(row[PCP_CITY_COL]))
    if PCP_STATE_COL and pd.notna(row.get(PCP_STATE_COL)): parts.append(str(row[PCP_STATE_COL]))
    return ", ".join(parts) if parts else "Unknown"

pcp_names     = np.array([pcp_display_name(r)    for _, r in pcp.iterrows()])
pcp_addresses = np.array([pcp_display_address(r) for _, r in pcp.iterrows()])


##############################################################################
# GENERATE SYNTHETIC RESIDENTS
##############################################################################

logger.info("Generating origins...")

origins = generate_population_weighted_points(blocks, N_SIMULATIONS)
origins["origin_id"] = np.arange(len(origins))

for col in RACE_COLS:
    origins[f"{col}_pct"] = np.where(
        origins["population"] > 0,
        origins[col] / origins["population"],
        np.nan,
    )


##############################################################################
# LOAD GTFS
##############################################################################

logger.info("Loading GTFS...")

feed      = ptg.load_feed(GTFS_ZIP, {})
stops     = feed.stops
stop_times = feed.stop_times

stops["station_complex"] = (
    stops["parent_station"]
    .fillna(stops["stop_id"].str.replace(r"[NS]$", "", regex=True))
    .astype(str)
)

stations = gpd.GeoDataFrame(
    stops,
    geometry=gpd.points_from_xy(stops.stop_lon, stops.stop_lat),
    crs="EPSG:4326",
)


##############################################################################
# LOAD AND MERGE ACCESSIBILITY FLAGS
##############################################################################

logger.info("Loading accessibility data...")

accessible_csv = pd.read_csv(ACCESSIBLE_STATIONS, dtype=str)

# Log ADA value distribution so flag mismatches are immediately visible.
# In this dataset ADA==1 means fully accessible (elevators at all entrances).
ada_numeric = pd.to_numeric(accessible_csv["ADA"], errors="coerce")
ada_counts  = ada_numeric.value_counts(dropna=False).sort_index()
logger.info("ADA value distribution in accessibility CSV:\n%s", ada_counts.to_string())

# ADA == 1: fully accessible (elevator service at all entrances/exits).
# Update this value if the source dataset changes its coding scheme.
ADA_ACCESSIBLE_VALUE = 1
accessible_csv["accessible"] = ada_numeric.fillna(0).eq(ADA_ACCESSIBLE_VALUE)

n_accessible_csv = accessible_csv["accessible"].sum()
logger.info(
    "  %d station(s) flagged ADA==%d (fully accessible) out of %d total.",
    n_accessible_csv, ADA_ACCESSIBLE_VALUE, len(accessible_csv),
)
if n_accessible_csv == 0:
    raise ValueError(
        f"No stations found with ADA=={ADA_ACCESSIBLE_VALUE} in {ACCESSIBLE_STATIONS}. "
        "Check ADA_ACCESSIBLE_VALUE against the distribution logged above."
    )

accessible_csv["GTFS Stop IDs"] = accessible_csv["GTFS Stop IDs"].astype(str).str.strip()

stops = stops.merge(
    accessible_csv[["GTFS Stop IDs", "accessible"]],
    left_on="station_complex",
    right_on="GTFS Stop IDs",
    how="left",
)
stops["accessible"] = stops["accessible"].fillna(False).astype(bool)

stations["accessible"] = (
    stations["stop_id"]
    .map(stops.set_index("stop_id")["accessible"])
    .fillna(False)
    .astype(bool)
)

n_accessible = int(stations["accessible"].sum())
if n_accessible == 0:
    raise ValueError(
        "No accessible stations were found after merging the MTA accessibility CSV. "
        "Check that 'GTFS Stop IDs' in the CSV matches 'station_complex' in the GTFS feed."
    )
logger.info("  %d accessible stations identified.", n_accessible)
logger.info("\n%s", stations[["stop_id", "stop_name", "accessible"]].value_counts("accessible"))


##############################################################################
# BUILD SUBWAY GRAPHS
#
# G_subway      — full network (all stations); used for standard cohort
# G_accessible  — accessible-only subgraph; used for accessible cohort.
#                 Because only accessible nodes are present, Dijkstra on this
#                 graph naturally finds paths that never touch an inaccessible
#                 intermediate station or alighting stop.
##############################################################################

##############################################################################
# BUILD STATION-COMPLEX LEVEL SUBWAY GRAPH
#
# The MTA GTFS encodes northbound and southbound platforms as separate stop
# IDs (e.g. R01N / R01S).  Building a graph on raw stop IDs produces one
# component per direction, fragmenting the network into ~12 pieces and making
# most of NYC appear to have no subway service.
#
# Fix: collapse all stops that share a station_complex into a single graph
# node before building edges.  Travel times are aggregated across all trips
# between each pair of complexes using the median scheduled time.
##############################################################################

logger.info("Collapsing directional stops into station complexes...")

# Map each raw stop_id → its station_complex ID
stop_to_complex = stops.set_index("stop_id")["station_complex"].to_dict()

# Build a deduplicated complex-level stations table for spatial lookups.
# Use the mean lat/lon of all stops within each complex as the complex location.
complex_agg = (
    stops.groupby("station_complex")
    .agg(
        stop_lat=("stop_lat", "mean"),
        stop_lon=("stop_lon", "mean"),
        stop_name=("stop_name", "first"),
        accessible=("accessible", "any"),   # complex is accessible if any stop is
    )
    .reset_index()
    .rename(columns={"station_complex": "complex_id"})
)

complexes = gpd.GeoDataFrame(
    complex_agg,
    geometry=gpd.points_from_xy(complex_agg.stop_lon, complex_agg.stop_lat),
    crs="EPSG:4326",
)

logger.info("  %d raw stops → %d station complexes.", len(stops), len(complexes))
logger.info("  Accessible complexes: %d", complexes["accessible"].sum())

# ── Step 1: compute median scheduled travel time between each complex pair ─────
# Use ALL trips to derive inter-complex travel times, then deduplicate.
logger.info("Computing scheduled travel times between station complexes...")
st = stop_times.sort_values(["trip_id", "stop_sequence"]).copy()
st["prev_stop_id"]    = st.groupby("trip_id")["stop_id"].shift(1)
st["prev_arrival"]    = st.groupby("trip_id")["arrival_time"].shift(1)
st["travel_time_min"] = (st["arrival_time"] - st["prev_arrival"]) / 60.0

st_edges = st.dropna(subset=["prev_stop_id", "travel_time_min"]).copy()
st_edges["complex_a"] = st_edges["prev_stop_id"].map(stop_to_complex)
st_edges["complex_b"] = st_edges["stop_id"].map(stop_to_complex)

# Drop intra-complex moves (N/S platforms of the same station)
st_edges = st_edges[st_edges["complex_a"] != st_edges["complex_b"]].copy()

# Treat as undirected: canonical (min, max) pair
st_edges["ca"] = st_edges[["complex_a", "complex_b"]].min(axis=1)
st_edges["cb"] = st_edges[["complex_a", "complex_b"]].max(axis=1)

# Keep only plausible travel times
st_edges = st_edges[
    (st_edges["travel_time_min"] > 0) & (st_edges["travel_time_min"] < 120)
].copy()

# Median across all trips for each complex pair
edge_times = (
    st_edges.groupby(["ca", "cb"])["travel_time_min"]
    .median()
    .to_dict()
)
logger.info("  %d unique inter-complex edges from stop_times.", len(edge_times))

# ── Step 2: add transfer edges from GTFS transfers.txt ────────────────────────
# transfers.txt encodes timed and free transfers between stops that are
# physically co-located (e.g. Times Sq A/C/E ↔ 42 St N/Q/R/W).  These are
# crucial for network connectivity — without them, lines that only share a
# timed transfer appear as separate components.
#
# Partridge does not expose transfers by default, so we read directly from
# the zip using pandas.
TRANSFER_WALK_MIN = 5.0   # default transfer time (minutes) when not specified
import zipfile, io

transfers_loaded = False
try:
    with zipfile.ZipFile(GTFS_ZIP) as zf:
        zip_names = zf.namelist()
        # Handle both flat and subdirectory zip structures
        tf_name = next(
            (n for n in zip_names if n.endswith("transfers.txt")), None
        )
        if tf_name is None:
            logger.info("  transfers.txt not found in %s — skipping.", GTFS_ZIP)
        else:
            with zf.open(tf_name) as tf:
                transfers = pd.read_csv(tf, dtype=str)
            logger.info(
                "  Loaded transfers.txt: %d rows, columns: %s",
                len(transfers), list(transfers.columns),
            )
            transfers["from_cx"] = transfers["from_stop_id"].map(stop_to_complex)
            transfers["to_cx"]   = transfers["to_stop_id"].map(stop_to_complex)
            transfers = transfers.dropna(subset=["from_cx", "to_cx"])
            transfers = transfers[transfers["from_cx"] != transfers["to_cx"]]

            if "min_transfer_time" in transfers.columns:
                transfers["t_min"] = (
                    pd.to_numeric(transfers["min_transfer_time"], errors="coerce")
                    .fillna(TRANSFER_WALK_MIN * 60)
                    / 60.0
                )
            else:
                transfers["t_min"] = TRANSFER_WALK_MIN

            n_before = len(edge_times)
            for _, tr in transfers.iterrows():
                ca  = min(tr["from_cx"], tr["to_cx"])
                cb  = max(tr["from_cx"], tr["to_cx"])
                existing = edge_times.get((ca, cb), np.inf)
                edge_times[(ca, cb)] = min(existing, float(tr["t_min"]))

            logger.info(
                "  Transfer edges: %d new complex pairs added (total edges: %d → %d).",
                len(edge_times) - n_before, n_before, len(edge_times),
            )
            transfers_loaded = True

except Exception as e:
    logger.warning("  Could not load transfers.txt: %s", e)

if not transfers_loaded:
    logger.warning(
        "  transfers.txt was not loaded.  Lines that only connect via "
        "timed transfers (e.g. 7 train ↔ main network at Times Sq) may "
        "appear as separate components.  Ensure transfers.txt is inside "
        "%s.", GTFS_ZIP,
    )
else:
    # Spot-check: the 7-train Times Sq complex (725) should connect to
    # the A/C/E Times Sq complex (A32) via a transfer edge
    check_pairs = [("725", "A32"), ("725", "L03"), ("631", "R11")]
    for ca, cb in check_pairs:
        key = (min(ca, cb), max(ca, cb))
        if key in edge_times:
            logger.info(
                "  Transfer check ✓: %s ↔ %s = %.1f min", ca, cb, edge_times[key]
            )
        else:
            logger.warning(
                "  Transfer check ✗: no edge between %s and %s — "
                "these stations may be in separate components.", ca, cb,
            )

# ── Step 3: build the graph from all edges ────────────────────────────────────
# Add every edge from edge_times (derived from both stop_times AND transfers).
# Do NOT use `if not has_edge` — we want every connection in the timetable
# to be represented, and edge_times already deduplicates via median/min.
logger.info("Building subway graphs...")

G_subway = nx.Graph()
for _, row in complexes.iterrows():
    G_subway.add_node(row.complex_id, accessible=bool(row.accessible))

# Add edges from timetable + transfers
for (ca, cb), weight in edge_times.items():
    if ca in G_subway and cb in G_subway:
        G_subway.add_edge(ca, cb, weight=weight)

# Also sweep trips to catch any edges that may have been excluded by the
# travel-time filter (e.g. very short hops with 0-second gap in timetable)
for trip_id, grp in tqdm(stop_times.groupby("trip_id"), desc="Sweep trips for missing edges"):
    grp     = grp.sort_values("stop_sequence")
    prev_cx = None
    for _, row in grp.iterrows():
        curr_cx = stop_to_complex.get(row.stop_id)
        if curr_cx is None:
            continue
        if prev_cx is not None and prev_cx != curr_cx:
            if not G_subway.has_edge(prev_cx, curr_cx):
                # Edge not in edge_times (filtered out) — add with default weight
                G_subway.add_edge(prev_cx, curr_cx, weight=3.0)
        prev_cx = curr_cx

logger.info(
    "  Graph after edge sweep: %d nodes, %d edges.",
    G_subway.number_of_nodes(), G_subway.number_of_edges(),
)

##############################################################################
# CONNECTED COMPONENTS
##############################################################################

components = list(nx.connected_components(G_subway))
component_lookup = {
    cx_id: i
    for i, comp in enumerate(components)
    for cx_id in comp
}
complexes["component"] = complexes["complex_id"].map(component_lookup)

n_components = len(components)
logger.info("=" * 60)
logger.info("SUBWAY GRAPH SUMMARY")
logger.info("  Nodes: %d  Edges: %d  Components: %d",
            G_subway.number_of_nodes(), G_subway.number_of_edges(), n_components)
sizes = sorted([(i, len(c)) for i, c in enumerate(components)], key=lambda x: -x[1])
for comp_i, comp_size in sizes:
    sample_ids  = list(components[comp_i])[:4]
    sample_names = []
    for cid in sample_ids:
        match = complexes.loc[complexes["complex_id"] == cid, "stop_name"]
        sample_names.append(match.values[0] if len(match) else str(cid))
    logger.info("    Component %d: %d complexes — e.g. %s", comp_i, comp_size, sample_names)

logger.info("=" * 60)
# (Spot-check runs after main_component_idx is computed below)

# ── Proximity-based inter-complex edges ──────────────────────────────────────
# The MTA subway has three historical divisions (IRT, BMT/IND, IND) whose
# stations are encoded with different complex ID prefixes in GTFS even when
# they occupy the same building (e.g. Times Sq 1/2/3 vs Times Sq A/C/E).
# transfers.txt does not reliably bridge all of these.  We add edges between
# any two complexes whose geographic centroids are within MAX_TRANSFER_M metres
# using the NYC projected CRS for accurate distance calculation.
MAX_TRANSFER_M   = 300    # metres — covers same-building transfers
PROXIMITY_WEIGHT = 5.0    # minutes — conservative in-station transfer time

complexes_proj = complexes.to_crs("EPSG:2263")   # NY State Plane (feet)
MAX_TRANSFER_FT = MAX_TRANSFER_M * 3.28084

from scipy.spatial import cKDTree as _cKDTree
cx_coords = np.array([(g.x, g.y) for g in complexes_proj.geometry])
cx_tree   = _cKDTree(cx_coords)
cx_ids    = complexes["complex_id"].values

n_proximity_edges = 0
pairs_checked     = set()
for idx_a, (x, y) in enumerate(cx_coords):
    nearby = cx_tree.query_ball_point([x, y], r=MAX_TRANSFER_FT)
    for idx_b in nearby:
        if idx_b <= idx_a:
            continue
        ca, cb = cx_ids[idx_a], cx_ids[idx_b]
        key    = (min(ca, cb), max(ca, cb))
        if key in pairs_checked:
            continue
        pairs_checked.add(key)
        if not G_subway.has_edge(ca, cb):
            G_subway.add_edge(ca, cb, weight=PROXIMITY_WEIGHT)
            n_proximity_edges += 1

logger.info(
    "  Added %d proximity-based inter-complex edges (within %dm).",
    n_proximity_edges, MAX_TRANSFER_M,
)

# Recompute components after proximity edges
components       = list(nx.connected_components(G_subway))
component_lookup = {cx_id: i for i, comp in enumerate(components) for cx_id in comp}
complexes["component"] = complexes["complex_id"].map(component_lookup)
n_components     = len(components)
sizes_after = sorted([(i, len(c)) for i, c in enumerate(components)], key=lambda x: -x[1])
logger.info("  Components after proximity edges: %d", n_components)
for comp_i, comp_size in sizes_after:
    sample_ids   = list(components[comp_i])[:3]
    sample_names = []
    for cid in sample_ids:
        match = complexes.loc[complexes["complex_id"] == cid, "stop_name"]
        sample_names.append(match.values[0] if len(match) else str(cid))
    logger.info("    Component %d: %d complexes — e.g. %s", comp_i, comp_size, sample_names)

# A component is walk-only if it is a real separate system (not a shuttle stub).
# After proximity edges, only truly isolated systems (SIR) remain disconnected.
MIN_WALK_ONLY_COMPLEXES = 5

main_component_idx   = max(range(n_components), key=lambda i: len(components[i]))
walk_only_components: set[int] = {
    i for i in range(n_components)
    if i != main_component_idx and len(components[i]) >= MIN_WALK_ONLY_COMPLEXES
}

logger.info(
    "  Main component: idx=%d, %d complexes.  Walk-only: %s",
    main_component_idx,
    len(components[main_component_idx]),
    {i: len(components[i]) for i in walk_only_components},
)

# Build G_accessible AFTER proximity edges so that accessible stations
# linked only by proximity edges are correctly connected to each other.
accessible_complex_ids = {
    n for n, d in G_subway.nodes(data=True) if d.get("accessible", False)
}
G_accessible = G_subway.subgraph(accessible_complex_ids).copy()
logger.info(
    "G_accessible rebuilt after proximity edges: %d nodes, %d edges.",
    G_accessible.number_of_nodes(), G_accessible.number_of_edges(),
)

# Spot-check: known complexes that should all be in the main component
SPOT_CHECK = {
    "725": "Times Sq-42 St (N/Q/R/W/1/2/3/7)",
    "L03": "14 St-Union Sq (L)",
    "A32": "42 St-Port Authority (A/C/E)",
    "D11": "161 St-Yankee Stadium (B/D/4)",
    "723": "74 St-Broadway (7 train)",
}
main_comp_nodes = components[main_component_idx]
logger.info("  Spot-check (all should be ✓ MAIN, idx=%d):", main_component_idx)
for cid, desc in SPOT_CHECK.items():
    status = "✓ MAIN" if cid in main_comp_nodes else "✗ ISOLATED"
    comp   = component_lookup.get(cid, "not in graph")
    logger.info("    %s  %-6s  comp=%-3s  %s", status, cid, comp, desc)

# Propagate complex-level component back to raw stations for spatial lookups
stations["complex_id"] = stations["stop_id"].map(stop_to_complex)
stations["component"]  = stations["complex_id"].map(component_lookup)

# accessible_stations: complex-level, for use in accessible-cohort routing
accessible_stations = complexes[complexes["accessible"]].copy().reset_index(drop=True)
accessible_stations["component"] = accessible_stations["complex_id"].map(component_lookup)

# Rename for consistent downstream use
# (simulation loop uses complex_id as the graph node key)
station_idx   = {cid: i for i, cid in enumerate(complexes["complex_id"].values)}
acc_sta_idx   = {cid: i for i, cid in enumerate(accessible_stations["complex_id"].values)}


##############################################################################
# INITIALIZE ACCESSIBLE COHORT DATAFRAMES
##############################################################################

origins_access = origins.copy()
pcp_access     = pcp.copy()
# accessible_stations and station_idx/acc_sta_idx already built above.



##############################################################################
# SNAP ALL POINTS TO THE WALK NETWORK
##############################################################################

logger.info("Snapping points to OSM walk network...")

origins_walk_nodes   = snap_points_to_network(origins,    G_walk)
pcp_walk_nodes       = snap_points_to_network(pcp,        G_walk)
# Snap station complexes (not raw directional stops) — one node per complex
complexes_walk_nodes = snap_points_to_network(complexes,  G_walk)

# complex_id → walk_node lookup for boarding/alighting walk time lookups
complex_id_to_walk_node = dict(zip(complexes["complex_id"].values, complexes_walk_nodes))
stations_walk_nodes = complexes_walk_nodes   # alias for matrix call below


##############################################################################
# PRE-COMPUTE WALK TIME MATRICES
#
# We compute four matrices up-front so the simulation loop does no walk-graph
# Dijkstra calls at all — only subway Dijkstra calls remain in the loop.
#
#   W_origin_to_station  [n_origins × n_stations]
#       Walk time from each origin to each station (boarding leg, standard).
#
#   W_origin_to_acc_station  [n_origins × n_accessible_stations]
#       Walk time from each origin to each accessible station (boarding leg,
#       accessible cohort). Only computed for accessible stations.
#
#   W_station_to_pcp  [n_stations × n_pcp]
#       Walk time from each station to each PCP (alighting leg, standard).
#
#   W_acc_station_to_pcp  [n_accessible_stations × n_pcp]
#       Walk time from each accessible station to each PCP (alighting leg,
#       accessible cohort).
#
#   W_origin_to_pcp  [n_origins × n_pcp]
#       Direct walk time from each origin to each PCP (no subway).
#       Shared by both cohorts as the rational-traveller floor.
#
# Each matrix uses reversed-Dijkstra from unique destination nodes, so the
# total number of Dijkstra calls is O(unique destinations) not O(origins×dests).
##############################################################################

# Convert the NetworkX walk graph to a scipy sparse matrix once.
# All matrix computations use this instead of G_walk directly, giving a
# 10-50× speedup (compiled C Dijkstra vs Python NetworkX).
logger.info("Building scipy sparse walk graph...")
from walk_network import build_scipy_graph
walk_csr, walk_node_list = build_scipy_graph(G_walk)
walk_node_index = {int(n): i for i, n in enumerate(walk_node_list)}
logger.info("  Sparse graph built: %d nodes, %d stored entries.",
            len(walk_node_list), walk_csr.nnz)

# Build a fingerprint of the subway graph so matrix caches are automatically
# invalidated when the graph changes (e.g. after fixing component connectivity).
# The fingerprint is a short hash of the sorted edge list + node count.
import hashlib, json
_graph_sig = json.dumps({
    "nodes": G_subway.number_of_nodes(),
    "edges": sorted((min(u,v), max(u,v)) for u, v in G_subway.edges()),
    "n_origins": len(origins),
    "n_pcp": len(pcp),
    # Increment when methodology changes (assignment method, walk caps, etc.)
    # to force cache invalidation without deleting files manually.
    "methodology_version": 4,
}, sort_keys=True)
_graph_hash = hashlib.md5(_graph_sig.encode()).hexdigest()[:8]
logger.info("Graph fingerprint: %s (used to version matrix caches)", _graph_hash)

MATRIX_CACHE_DIR = DATA_DIR / "matrices" / _graph_hash
MATRIX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
logger.info(
    "Pre-computing walk time matrices (cached to %s)...", MATRIX_CACHE_DIR
)
logger.info("  First run: each matrix takes 1-20 min. Subsequent runs load from cache.")
logger.info("  Cache is keyed by graph+data fingerprint — automatically invalidated on change.")

acc_station_walk_nodes = np.array([
    complex_id_to_walk_node[cid]
    for cid in accessible_stations["complex_id"].values
])

logger.info("  Origin → station walk times...")
W_origin_to_station = walk_time_matrix(
    origins_walk_nodes, stations_walk_nodes,
    walk_csr, walk_node_index,
    label="origin_to_station",
    cache_path=MATRIX_CACHE_DIR / "origin_to_station.npz",
)

logger.info("  Origin → accessible station walk times...")
W_origin_to_acc_station = walk_time_matrix(
    origins_walk_nodes, acc_station_walk_nodes,
    walk_csr, walk_node_index,
    label="origin_to_acc_station",
    cache_path=MATRIX_CACHE_DIR / "origin_to_acc_station.npz",
)

logger.info("  Station → PCP walk times...")
W_station_to_pcp = walk_time_matrix(
    stations_walk_nodes, pcp_walk_nodes,
    walk_csr, walk_node_index,
    label="station_to_pcp",
    cache_path=MATRIX_CACHE_DIR / "station_to_pcp.npz",
)

logger.info("  Accessible station → PCP walk times...")
W_acc_station_to_pcp = walk_time_matrix(
    acc_station_walk_nodes, pcp_walk_nodes,
    walk_csr, walk_node_index,
    label="acc_station_to_pcp",
    cache_path=MATRIX_CACHE_DIR / "acc_station_to_pcp.npz",
)

logger.info("  Origin → PCP direct walk times...")
W_origin_to_pcp = walk_time_matrix(
    origins_walk_nodes, pcp_walk_nodes,
    walk_csr, walk_node_index,
    label="origin_to_pcp",
    cache_path=MATRIX_CACHE_DIR / "origin_to_pcp.npz",
)

logger.info("Walk time matrices complete.")
# The 1-minute minimum floor is applied inside walk_time_matrix() in
# walk_network.py before caching, so all matrices already have it applied.

# Index mappings already built in graph section (station_idx, acc_sta_idx).


##############################################################################
# ASSIGN NEAREST STATIONS BASED ON WALK NETWORK TIMES
##############################################################################

logger.info("Assigning nearest stations based on OSM walk network times (not geographic KD-tree)...")

cx_ids_arr     = complexes["complex_id"].values
acc_cx_ids_arr = accessible_stations["complex_id"].values
acc_comp_arr   = accessible_stations["component"].values

# ── Standard cohort ───────────────────────────────────────────────────────────
std_nearest = []
for i in range(len(origins)):
    walk_times = W_origin_to_station[i]          # [n_complexes]
    reachable  = walk_times <= MAX_BOARDING_WALK_MIN
    if not np.any(reachable):
        std_nearest.append(None)                  # walk-only fallback
    else:
        best = int(np.argmin(np.where(reachable, walk_times, np.inf)))
        std_nearest.append(cx_ids_arr[best])

origins["nearest_station"] = std_nearest
origins["component"]       = origins["nearest_station"].map(component_lookup)

# ── Accessible cohort ─────────────────────────────────────────────────────────
# Must be on the same component as the origin's standard station so that
# accessible vs. standard comparisons are apples-to-apples.
acc_nearest = []
for i in range(len(origins)):
    std_comp   = origins.iloc[i]["component"]
    walk_times = W_origin_to_acc_station[i]      # [n_accessible_stations]
    reachable  = (
        (walk_times <= MAX_BOARDING_WALK_MIN)
        & np.array([c == std_comp for c in acc_comp_arr])
    )
    if not np.any(reachable):
        acc_nearest.append(np.nan)
    else:
        best = int(np.argmin(np.where(reachable, walk_times, np.inf)))
        acc_nearest.append(acc_cx_ids_arr[best])

origins_access["nearest_station"] = acc_nearest
origins_access["component"]       = origins_access["nearest_station"].map(component_lookup)

# PCP component assignment (used only for logging, not the simulation loop)
pcp_coords_geo = np.array([(g.x, g.y) for g in pcp.geometry])
cx_coords_geo  = np.array([(g.x, g.y) for g in complexes.geometry])
cx_tree_geo    = cKDTree(cx_coords_geo)
_, p_idx = cx_tree_geo.query(pcp_coords_geo)
pcp["nearest_station"] = cx_ids_arr[p_idx]
pcp["component"]       = pcp["nearest_station"].map(component_lookup)
pcp_access["nearest_station"] = pcp["nearest_station"]   # accessible PCP lookup unused in loop
pcp_access["component"]       = pcp["component"]

n_no_std_origin    = sum(s is None for s in origins["nearest_station"])
n_no_access_origin = origins_access["nearest_station"].isna().sum()
logger.info(
    "  %d origins have no reachable standard station (walk-only fallback).",
    n_no_std_origin,
)
logger.info(
    "  %d origins have no accessible station within %d min walk (accessible fallback).",
    n_no_access_origin, MAX_BOARDING_WALK_MIN,
)

##############################################################################
# SANITY CHECK: accessible boarding walk ≥ best-of-all-stations walk
#
# The standard cohort picks the single walk-closest complex (from
# W_origin_to_station argmin).  The accessible cohort picks the walk-closest
# accessible complex on the same component.  Since accessible complexes are a
# strict subset of all complexes, the accessible walk time must be ≥ the
# standard walk time.  Log violations as warnings rather than raising, since
# floating-point ties can produce tiny inversions.
##############################################################################

n_violations = 0
for i in range(len(origins)):
    std_station = origins.iloc[i]["nearest_station"]
    acc_station = origins_access.iloc[i]["nearest_station"]
    if pd.isna(acc_station) or pd.isna(std_station):
        continue
    si = station_idx.get(std_station)
    ai = acc_sta_idx.get(acc_station)
    if si is None or ai is None:
        continue
    w_std = float(W_origin_to_station[i, si])
    w_acc = float(W_origin_to_acc_station[i, ai])
    if w_acc < w_std - 0.1:   # 0.1 min tolerance for floating-point noise
        n_violations += 1
        if n_violations <= 5:
            logger.warning(
                "Sanity: origin %d accessible walk (%.2f min to %s) < "
                "standard walk (%.2f min to %s) — check complex geometry.",
                i, w_acc, acc_station, w_std, std_station,
            )

if n_violations:
    logger.warning(
        "%d origin(s) had accessible walk time < standard walk time. "
        "This can happen when complex mean-lat/lon differs from the OSM snap point. "
        "These origins are handled correctly in the simulation loop because both "
        "cohorts always take min(subway, direct_walk).",
        n_violations,
    )
else:
    logger.info("Sanity check passed: accessible walk ≥ standard walk for all origins.")


##############################################################################
# PRE-LOOP DIAGNOSTICS
##############################################################################

# 1. Check alignment between complexes and G_subway nodes
n_complexes_total   = len(complexes)
n_in_graph          = sum(1 for cid in complexes["complex_id"] if cid in G_subway)
n_in_acc_graph      = sum(1 for cid in complexes["complex_id"] if cid in G_accessible)
n_accessible_cxs    = int(complexes["accessible"].sum())
logger.info(
    "Complex alignment: %d total | %d in G_subway | %d accessible | %d in G_accessible",
    n_complexes_total, n_in_graph, n_accessible_cxs, n_in_acc_graph,
)

# 2. Origin component summary
comp_counts = origins["component"].value_counts(dropna=False).sort_values(ascending=False)
logger.info("Origin component distribution (top 10):\n%s", comp_counts.head(10).to_string())

n_null_comp  = origins["component"].isna().sum()
n_walk_comp  = origins["component"].isin(walk_only_components).sum()
n_main_comp  = origins["component"].eq(main_component_idx).sum()
n_other_comp = len(origins) - n_null_comp - n_walk_comp - n_main_comp
logger.info(
    "Origins: main_component=%d | walk_only_component=%d | null_component=%d | other=%d",
    n_main_comp, n_walk_comp, n_null_comp, n_other_comp,
)

# 3. Accessible station assignment summary
n_has_acc   = origins_access["nearest_station"].notna().sum()
n_lacks_acc = origins_access["nearest_station"].isna().sum()
logger.info(
    "Accessible station assignment: %d have accessible station | %d do not",
    n_has_acc, n_lacks_acc,
)

# 4. Sample of first 5 origins showing all key fields
logger.info("Sample of first 5 origins:")
for i in range(min(5, len(origins))):
    row        = origins.iloc[i]
    row_access = origins_access.iloc[i]
    comp       = row["component"]
    in_wonly   = comp in walk_only_components if pd.notna(comp) else "N/A (null)"
    in_graph   = row["nearest_station"] in G_subway if pd.notna(row["nearest_station"]) else False
    logger.info(
        "  [%d] nearest=%s comp=%s walk_only=%s in_graph=%s | acc_nearest=%s",
        i, row["nearest_station"], comp, in_wonly, in_graph, row_access["nearest_station"],
    )

##############################################################################
# SIMULATION LOOP
##############################################################################

logger.info("Running simulations...")

results = []

for i in tqdm(range(len(origins))):

    row        = origins.iloc[i]
    row_access = origins_access.iloc[i]

    start_normal = row["nearest_station"]
    start_access = row_access["nearest_station"]

    if start_normal is None or (isinstance(start_normal, float) and np.isnan(start_normal)):
        start_normal = "__walk_only__"   # sentinel — handled by has_subway_service=False below

    origin_component   = origins.iloc[i]["component"]
    has_subway_service = (
        pd.notna(origin_component)
        and int(origin_component) not in walk_only_components
        and start_normal != "__walk_only__"
    )

    # Direct walk time (OSM network) from this origin to every PCP.
    direct_walk_times = W_origin_to_pcp[i].astype(np.float64)

    if np.all(direct_walk_times == 0) or np.all(~np.isfinite(direct_walk_times)):
        logger.warning(
            "Origin %d: direct walk times are all %s — snapping may have failed.",
            i, "zero" if np.all(direct_walk_times == 0) else "inf",
        )

    # ── Determine whether this origin has real subway service ─────────────────
    # Origins on small isolated components (e.g. Staten Island Railway stubs)
    # have no through-service to the main network.  Both cohorts are walk-only
    # and receive identical times; subway_service=False marks this condition.
    origin_component   = origins.iloc[i]["component"]
    has_subway_service = (
        pd.notna(origin_component)
        and int(origin_component) not in walk_only_components
    )

    # ── Standard cohort ───────────────────────────────────────────────────────
    # Cap direct walk: PCPs beyond MAX_DIRECT_WALK_MIN are only reachable by subway.
    capped_direct = np.where(direct_walk_times <= MAX_DIRECT_WALK_MIN,
                             direct_walk_times, np.inf)

    if not has_subway_service:
        clinic_times_normal = capped_direct.copy()
    else:
        lengths_normal = nx.single_source_dijkstra_path_length(
            G_subway, start_normal, weight="weight"
        )
        # Cap boarding walk at MAX_BOARDING_WALK_MIN.
        walk_to_start = float(W_origin_to_station[i, station_idx[start_normal]])

        subway_times_normal = np.full(len(pcp), np.inf)
        for alighting_cx, subway_min in lengths_normal.items():
            ai = station_idx.get(alighting_cx)
            if ai is None:
                continue
            walk_from = W_station_to_pcp[ai].astype(np.float64)
            # Cap alighting walk: ignore this station for unreachable PCPs.
            walk_from = np.where(walk_from <= MAX_BOARDING_WALK_MIN,
                                 walk_from, np.inf)
            total = walk_to_start + subway_min + walk_from
            np.minimum(subway_times_normal, total, out=subway_times_normal)

        clinic_times_normal = np.minimum(subway_times_normal, capped_direct)

    nearest_normal = float(clinic_times_normal.min())

    # ── Accessible cohort ─────────────────────────────────────────────────────
    if not has_subway_service:
        # No subway on this component — both cohorts identical, walk-only.
        clinic_times_access = capped_direct.copy()
        subway_accessible   = False

    elif pd.isna(start_access):
        clinic_times_access = capped_direct.copy()
        subway_accessible   = False

    elif start_access not in G_accessible:
        logger.warning(
            "Origin %d: accessible start station %s is isolated in G_accessible "
            "— falling back to walk only.", i, start_access
        )
        clinic_times_access = capped_direct.copy()
        subway_accessible   = False

    else:
        lengths_access = nx.single_source_dijkstra_path_length(
            G_accessible, start_access, weight="weight"
        )
        walk_to_acc_start = float(W_origin_to_acc_station[i, acc_sta_idx[start_access]])

        subway_times_access = np.full(len(pcp), np.inf)
        for alighting_cx, subway_min in lengths_access.items():
            ai = acc_sta_idx.get(alighting_cx)
            if ai is None:
                continue
            walk_from = W_acc_station_to_pcp[ai].astype(np.float64)
            walk_from = np.where(walk_from <= MAX_BOARDING_WALK_MIN,
                                 walk_from, np.inf)
            total = walk_to_acc_start + subway_min + walk_from
            np.minimum(subway_times_access, total, out=subway_times_access)

        clinic_times_access = np.minimum(subway_times_access, capped_direct)
        subway_accessible   = True

    nearest_access = float(clinic_times_access.min())

    # Sanity: accessible time should never beat standard after walk-floor
    if nearest_access < nearest_normal - 1e-9:
        logger.warning(
            "Origin %d: accessible (%.4f) < standard (%.4f) — capping. "
            "Standard start=%s, accessible start=%s.",
            i, nearest_access, nearest_normal, start_normal, start_access,
        )
        clinic_times_access = np.minimum(clinic_times_access, clinic_times_normal)
        nearest_access = float(clinic_times_access.min())
        nearest_pcp_idx_access = int(np.argmin(clinic_times_access))
        nearest_pcp_acc_row = pcp.iloc[nearest_pcp_idx_access]

    # Identify which PCP is nearest for each cohort
    nearest_pcp_idx_normal = int(np.argmin(clinic_times_normal))
    nearest_pcp_idx_access = int(np.argmin(clinic_times_access))
    nearest_pcp_std_row    = pcp.iloc[nearest_pcp_idx_normal]
    nearest_pcp_acc_row    = pcp.iloc[nearest_pcp_idx_access]

    record = {
        "origin_id":                        row["origin_id"],
        "origin_latitude":                  row.geometry.y,
        "origin_longitude":                 row.geometry.x,
        "bctcb2020":                        row["bctcb2020"],
        "boroname":                         row["boroname"],
        "borocode":                         row["borocode"],
        "subway_service":                   has_subway_service,
        "subway_accessible":                subway_accessible,
        "nearest_station_standard":         start_normal,
        "nearest_station_accessible":       start_access,
        "nearest_pcp_standard":             nearest_normal,
        "nearest_pcp_standard_name":        pcp_names[nearest_pcp_idx_normal],
        "nearest_pcp_standard_address":     pcp_addresses[nearest_pcp_idx_normal],
        "nearest_pcp_standard_latitude":    nearest_pcp_std_row.geometry.y,
        "nearest_pcp_standard_longitude":   nearest_pcp_std_row.geometry.x,
        "nearest_pcp_accessible":           nearest_access,
        "nearest_pcp_accessible_name":      pcp_names[nearest_pcp_idx_access],
        "nearest_pcp_accessible_address":   pcp_addresses[nearest_pcp_idx_access],
        "nearest_pcp_accessible_latitude":  nearest_pcp_acc_row.geometry.y,
        "nearest_pcp_accessible_longitude": nearest_pcp_acc_row.geometry.x,
    }

    for col in RACE_COLS:
        record[f"{col}_pct"] = getattr(row, f"{col}_pct", np.nan)

    for t in ACCESS_THRESHOLDS:
        record[f"pcp_{t}m_standard"]   = int(np.sum(clinic_times_normal <= t))
        record[f"pcp_{t}m_accessible"] = int(np.sum(clinic_times_access <= t))

    results.append(record)


##############################################################################
# POST-PROCESS AND EXPORT
##############################################################################

if not results:
    raise RuntimeError(
        "No simulation results were produced. "
        "All origins may have been skipped due to missing station assignments."
    )

results_df = pd.DataFrame(results)

results_df["difference_minutes"] = (
    results_df["nearest_pcp_accessible"] - results_df["nearest_pcp_standard"]
)

results_df["accessibility_ratio"] = np.where(
    results_df["pcp_30m_standard"] > 0,
    results_df["pcp_30m_accessible"] / results_df["pcp_30m_standard"],
    np.nan,
)

results_df["desert"] = results_df["pcp_30m_accessible"] == 0

results_df.to_csv(OUTPUT_RESULTS, index=False)

# Compute borough-level metrics
logger.info("Computing borough-level accessibility metrics...")
borough_metrics = []
for b_name, b_df in results_df.groupby("boroname"):
    b_subway_mask = b_df["subway_accessible"]
    
    # Calculate desert rates
    desert_rate_std = (b_df["pcp_30m_standard"] == 0).mean() * 100
    desert_rate_acc = (b_df["pcp_30m_accessible"] == 0).mean() * 100
    
    # Standard travel times
    mean_time_std = b_df["nearest_pcp_standard"].replace(np.inf, np.nan).mean()
    median_time_std = b_df["nearest_pcp_standard"].replace(np.inf, np.nan).median()
    
    # Accessible travel times
    mean_time_acc = b_df["nearest_pcp_accessible"].replace(np.inf, np.nan).mean()
    median_time_acc = b_df["nearest_pcp_accessible"].replace(np.inf, np.nan).median()
    
    # Difference in travel time
    mean_diff = b_df["difference_minutes"].mean()
    median_diff = b_df["difference_minutes"].median()
    
    # Accessibility ratio
    mean_ratio = b_df["accessibility_ratio"].mean()
    
    # Three-way breakdown: no-service / accessible-fallback / full-accessible
    pct_subway_service     = b_df["subway_service"].mean() * 100 if "subway_service" in b_df.columns else 100.0
    pct_subway_accessible  = b_subway_mask.mean() * 100
    pct_no_service         = (~b_df["subway_service"]).mean() * 100 if "subway_service" in b_df.columns else 0.0
    pct_acc_fallback       = (b_df["subway_service"] & ~b_df["subway_accessible"]).mean() * 100 if "subway_service" in b_df.columns else 0.0
    
    # Reachable PCPs within thresholds
    mean_pcps_15m_std = b_df["pcp_15m_standard"].mean()
    mean_pcps_15m_acc = b_df["pcp_15m_accessible"].mean()
    mean_pcps_30m_std = b_df["pcp_30m_standard"].mean()
    mean_pcps_30m_acc = b_df["pcp_30m_accessible"].mean()
    mean_pcps_45m_std = b_df["pcp_45m_standard"].mean()
    mean_pcps_45m_acc = b_df["pcp_45m_accessible"].mean()

    borough_metrics.append({
        "borough": b_name,
        "sample_size": len(b_df),
        "pct_subway_service": pct_subway_service,
        "pct_no_service": pct_no_service,
        "pct_acc_fallback": pct_acc_fallback,
        "pct_subway_accessible": pct_subway_accessible,
        "mean_time_standard_min": mean_time_std,
        "median_time_standard_min": median_time_std,
        "mean_time_accessible_min": mean_time_acc,
        "median_time_accessible_min": median_time_acc,
        "mean_difference_min": mean_diff,
        "median_difference_min": median_diff,
        "mean_accessibility_ratio": mean_ratio,
        "desert_rate_standard_pct": desert_rate_std,
        "desert_rate_accessible_pct": desert_rate_acc,
        "mean_pcps_15m_standard": mean_pcps_15m_std,
        "mean_pcps_15m_accessible": mean_pcps_15m_acc,
        "mean_pcps_30m_standard": mean_pcps_30m_std,
        "mean_pcps_30m_accessible": mean_pcps_30m_acc,
        "mean_pcps_45m_standard": mean_pcps_45m_std,
        "mean_pcps_45m_accessible": mean_pcps_45m_acc,
    })

borough_metrics_df = pd.DataFrame(borough_metrics)
borough_output_path = Path("output") / f"borough_summary_results_{_provider_tag}.csv"
borough_metrics_df.to_csv(borough_output_path, index=False)
logger.info("Borough summary written to %s", borough_output_path)

print("\n" + "="*80)
print("BOROUGH-LEVEL ACCESSIBILITY SUMMARY")
print("="*80)
print(borough_metrics_df[[
    "borough",
    "sample_size",
    "pct_subway_service",
    "pct_subway_accessible",
    "mean_time_standard_min", 
    "mean_time_accessible_min", 
    "mean_difference_min",
    "desert_rate_standard_pct",
    "desert_rate_accessible_pct"
]].to_string(index=False, formatters={
    "pct_subway_service":    "{:.1f}%".format,
    "pct_subway_accessible": "{:.1f}%".format,
    "mean_time_standard_min": "{:.2f}".format,
    "mean_time_accessible_min": "{:.2f}".format,
    "mean_difference_min": "{:.2f}".format,
    "desert_rate_standard_pct": "{:.1f}%".format,
    "desert_rate_accessible_pct": "{:.1f}%".format,
}))
print("="*80 + "\n")


logger.info("Results written to %s  (%d rows)", OUTPUT_RESULTS, len(results_df))

assert results_df["nearest_pcp_accessible"].isna().sum() == 0, (
    "nearest_pcp_accessible should never be NaN."
)


##############################################################################
# SUMMARY STATISTICS
##############################################################################

# Three mutually exclusive origin categories:
#   no_service_mask  — walk-only component (e.g. Staten Island); both cohorts
#                      get identical walk-only times; subway_service=False
#   acc_fallback_mask — on main network but no accessible station on component;
#                       accessible cohort walks only; subway_service=True,
#                       subway_accessible=False
#   subway_mask       — full accessible subway routing available;
#                       subway_service=True, subway_accessible=True
no_service_mask  = ~results_df["subway_service"]
acc_fallback_mask = (
    results_df["subway_service"] & ~results_df["subway_accessible"]
)
subway_mask      = results_df["subway_service"] & results_df["subway_accessible"]

# Legacy alias kept for any downstream code that references walk_only_mask
walk_only_mask   = ~results_df["subway_accessible"]   # no_service + acc_fallback

time_cols    = ["nearest_pcp_standard", "nearest_pcp_accessible", "difference_minutes"]
summary_cols = [
    f"pcp_{t}m_{cohort}"
    for t in ACCESS_THRESHOLDS
    for cohort in ("standard", "accessible")
]

n_subway      = subway_mask.sum()
n_acc_fallback = acc_fallback_mask.sum()
n_no_service  = no_service_mask.sum()
logger.info(
    "Origin breakdown: %d subway-accessible | %d accessible-fallback "
    "(main network, no elevator) | %d no-service (walk-only component)",
    n_subway, n_acc_fallback, n_no_service,
)

print("\n--- Travel time to nearest PCP (subway-accessible origins, n=%d) ---" % n_subway)
print("  Both cohorts use subway; accessible cohort restricted to elevator stations.")
print(results_df.loc[subway_mask, time_cols].describe())

if acc_fallback_mask.any():
    print("\n--- Travel time to nearest PCP (main-network, no accessible station, n=%d) ---" % n_acc_fallback)
    print("  Standard cohort uses subway. Accessible cohort walks only (no elevator entry on component).")
    print(results_df.loc[acc_fallback_mask, time_cols].describe())

if no_service_mask.any():
    print("\n--- Travel time to nearest PCP (no subway service, n=%d) ---" % n_no_service)
    print("  Origins on isolated subway components (e.g. shuttle stubs with no accessible station).")
    print("  Both cohorts are walk-only and identical. Staten Island excluded from simulation.")
    print(results_df.loc[no_service_mask, time_cols].describe())

# Save travel time summaries to CSV
def _describe_to_csv(df_subset, label, path):
    desc = df_subset[time_cols].describe()
    desc.insert(0, "cohort", label)
    desc.to_csv(path)

summary_dir = Path("output") / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)

_describe_to_csv(results_df.loc[subway_mask],       "subway_accessible",  summary_dir / "travel_time_subway_accessible.csv")
_describe_to_csv(results_df.loc[acc_fallback_mask], "acc_fallback",       summary_dir / "travel_time_acc_fallback.csv")
_describe_to_csv(results_df.loc[no_service_mask],   "no_subway_service",  summary_dir / "travel_time_no_service.csv")
_describe_to_csv(results_df,                        "all_origins",        summary_dir / "travel_time_all.csv")
logger.info("Travel time summaries written to %s", summary_dir)

print("\n--- PCP counts by threshold (subway-accessible origins only) ---")
print(results_df.loc[subway_mask, summary_cols].describe())

if acc_fallback_mask.any():
    print("\n--- PCP counts by threshold (main-network accessible-fallback origins) ---")
    print(results_df.loc[acc_fallback_mask, summary_cols].describe())

if no_service_mask.any():
    print("\n--- PCP counts by threshold (no-service walk-only origins) ---")
    print(results_df.loc[no_service_mask, summary_cols].describe())

# Save PCP count summaries to CSV
for mask, label in [(subway_mask, "subway_accessible"), (acc_fallback_mask, "acc_fallback"),
                    (no_service_mask, "no_service"), (pd.Series([True]*len(results_df)), "all")]:
    desc = results_df.loc[mask, summary_cols].describe()
    desc.insert(0, "cohort", label)
    desc.to_csv(summary_dir / f"pcp_counts_{label}.csv")
logger.info("PCP count summaries written to %s", summary_dir)


##############################################################################
# RACIAL DISPARITY ANALYSIS
##############################################################################

race_pct_cols = [f"{c}_pct" for c in RACE_COLS]

for race in race_pct_cols:
    qcol = race.replace("_pct", "_quartile")
    results_df[qcol] = pd.qcut(
        results_df[race], q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
    )


def print_disparity_by_quartile(df: pd.DataFrame, label: str) -> None:
    """Print and save racial disparity tables and ANOVA for a given results subset."""
    print(f"\n{'#' * 80}")
    print(f"# DISPARITY BY RACE/ETHNICITY QUARTILE — {label}")
    print(f"{'#' * 80}")

    all_summaries = []
    anova_rows    = []

    for race in race_pct_cols:
        qcol = race.replace("_pct", "_quartile")
        print(f"\n{'=' * 80}")
        print(race)
        print("=" * 80)
        summary = (
            df.groupby(qcol)[time_cols]
            .agg(["count", "mean", "median", "std"])
            .round(2)
        )
        print(summary)
        flat = summary.copy()
        flat.columns = ["_".join(c) for c in flat.columns]
        flat.insert(0, "race_group", race)
        flat.insert(1, "cohort", label)
        all_summaries.append(flat.reset_index())

    print(f"\n--- One-way ANOVA: difference_minutes across quartiles ({label}) ---")
    for race in race_pct_cols:
        qcol = race.replace("_pct", "_quartile")
        groups = [
            df.loc[df[qcol] == q, "difference_minutes"].replace(np.inf, np.nan).dropna()
            for q in df[qcol].dropna().unique()
        ]
        if len(groups) < 2:
            print(f"{race}: not enough quartile groups for ANOVA (n={len(groups)})")
            anova_rows.append({"race_group": race, "cohort": label, "F": None, "p": None, "note": "insufficient groups"})
            continue
        f_stat, p_val = f_oneway(*groups)
        print(f"{race}: F={f_stat:.2f}, p={p_val:.5f}")
        anova_rows.append({"race_group": race, "cohort": label, "F": round(f_stat, 4), "p": round(p_val, 6)})

    # Write CSVs
    safe_label = label.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "")
    if all_summaries:
        pd.concat(all_summaries).to_csv(summary_dir / f"disparity_{safe_label}.csv", index=False)
    if anova_rows:
        pd.DataFrame(anova_rows).to_csv(summary_dir / f"anova_{safe_label}.csv", index=False)


print_disparity_by_quartile(
    results_df[subway_mask].copy(), "SUBWAY-ACCESSIBLE ORIGINS"
)
if walk_only_mask.any():
    print_disparity_by_quartile(
        results_df[walk_only_mask].copy(), "WALK-ONLY FALLBACK ORIGINS"
    )
print_disparity_by_quartile(
    results_df.copy(), "ALL ORIGINS (subway + walk-only combined)"
)