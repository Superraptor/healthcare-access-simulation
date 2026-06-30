"""
diagnose_walk_network.py

Run this standalone to verify the walk network and walk time matrices are
producing sensible values before running the full simulation.

Expected sanity values for NYC:
  - A walk from Times Square to Grand Central (~800m) should be ~10 minutes.
  - Origin → nearest PCP mean should be roughly 10–25 minutes.
  - Origin → nearest station mean should be roughly 3–10 minutes.
"""

from pathlib import Path
import numpy as np
import geopandas as gpd
import networkx as nx
from shapely.geometry import Point

from walk_network import load_or_build_walk_network, snap_points_to_network, walk_time_matrix

DATA_DIR = Path("data")

print("Loading boundary and walk network...")
boundary = gpd.read_file(DATA_DIR / "Borough_Boundaries_20260618.geojson")
G_walk   = load_or_build_walk_network(boundary, DATA_DIR)

# ── 1. Sanity-check edge weights ──────────────────────────────────────────────
print("\n--- Edge weight sample (first 10 edges) ---")
for u, v, data in list(G_walk.edges(data=True))[:10]:
    length = data.get("length", "MISSING")
    ttm    = data.get("travel_time_min", "MISSING")
    print(f"  {u} → {v}  length={length:.1f} ft  travel_time_min={ttm}")

edges_with_ttm = [
    d["travel_time_min"]
    for _, _, d in G_walk.edges(data=True)
    if "travel_time_min" in d
]
if edges_with_ttm:
    arr = np.array(edges_with_ttm, dtype=float)
    print(f"\n  travel_time_min stats across all edges:")
    print(f"    min={arr.min():.4f}  mean={arr.mean():.4f}  "
          f"median={np.median(arr):.4f}  max={arr.max():.4f}")
    print(f"    Values < 0.01 min: {(arr < 0.01).sum()} / {len(arr)}")
    print(f"    Values > 60 min:   {(arr > 60).sum()} / {len(arr)}")
else:
    print("  WARNING: no edges have travel_time_min — weights are missing!")

# ── 2. Known-distance benchmark: Times Square → Grand Central ─────────────────
# Times Square: approx 40.7580° N, 73.9855° W
# Grand Central: approx 40.7527° N, 73.9772° W
# Real walk: ~10 minutes, ~800m

print("\n--- Known-distance benchmark: Times Square → Grand Central ---")
test_points = gpd.GeoDataFrame(
    {"name": ["Times Square", "Grand Central"]},
    geometry=[Point(-73.9855, 40.7580), Point(-73.9772, 40.7527)],
    crs="EPSG:4326",
)
test_nodes = snap_points_to_network(test_points, G_walk)
print(f"  Times Square snapped to node: {test_nodes[0]}")
print(f"  Grand Central snapped to node: {test_nodes[1]}")

mat = walk_time_matrix(
    np.array([test_nodes[0]]),
    np.array([test_nodes[1]]),
    G_walk,
)
print(f"  Walk time Times Sq → Grand Central: {mat[0, 0]:.2f} min  (expected ~10 min)")

# Also check reverse
mat_rev = walk_time_matrix(
    np.array([test_nodes[1]]),
    np.array([test_nodes[0]]),
    G_walk,
)
print(f"  Walk time Grand Central → Times Sq: {mat_rev[0, 0]:.2f} min  (expected ~10 min)")

# ── 3. Check graph CRS and node coordinates ───────────────────────────────────
print("\n--- Graph CRS and node coordinate range ---")
graph_crs = G_walk.graph.get("crs", "NOT SET")
print(f"  Graph CRS: {graph_crs}")

xs = [d.get("x", np.nan) for _, d in G_walk.nodes(data=True)]
ys = [d.get("y", np.nan) for _, d in G_walk.nodes(data=True)]
xs = np.array(xs, dtype=float)
ys = np.array(ys, dtype=float)
print(f"  Node x range: [{xs.min():.1f}, {xs.max():.1f}]")
print(f"  Node y range: [{ys.min():.1f}, {ys.max():.1f}]")
print(f"  (EPSG:2263 NY feet: x≈900k–1.07M, y≈120k–270k)")
print(f"  (EPSG:4326 WGS84:  x≈-74.3 to -73.7, y≈40.5 to 40.9)")

# ── 4. Simulate one origin → nearest PCP walk time from the matrix ────────────
print("\n--- Simulating a sample origin → PCP walk time ---")
import pandas as pd
import partridge as ptg

GEOCODE_CACHE = Path("output") / "nppes_geocode_cache.csv"
if GEOCODE_CACHE.exists():
    pcp_raw = pd.read_csv(GEOCODE_CACHE)
    if "status" in pcp_raw.columns:
        pcp_raw = pcp_raw[pcp_raw["status"] == "success"]
    pcp_raw["latitude"]  = pd.to_numeric(pcp_raw["latitude"],  errors="coerce")
    pcp_raw["longitude"] = pd.to_numeric(pcp_raw["longitude"], errors="coerce")
    pcp_raw = pcp_raw.dropna(subset=["latitude", "longitude"]).head(20)

    pcp_gdf = gpd.GeoDataFrame(
        pcp_raw,
        geometry=gpd.points_from_xy(pcp_raw["longitude"], pcp_raw["latitude"]),
        crs="EPSG:4326",
    )
    pcp_nodes = snap_points_to_network(pcp_gdf, G_walk)

    # Use Times Square as a sample origin
    origin_node = np.array([test_nodes[0]])
    mat_sample  = walk_time_matrix(origin_node, pcp_nodes, G_walk)
    print(f"  Walk times from Times Square to first 20 PCPs (minutes):")
    print(f"    {np.round(mat_sample[0], 2)}")
    finite = mat_sample[mat_sample < np.inf]
    if len(finite):
        print(f"    min={finite.min():.2f}  mean={finite.mean():.2f}  max={finite.max():.2f}")
    else:
        print("    ALL INFINITE — snapping or routing failure")
else:
    print(f"  Skipped: {GEOCODE_CACHE} not found.")

print("\nDiagnostics complete.")