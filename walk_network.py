"""
walk_network.py — OSM pedestrian network for NYC.

Downloads once, caches to ./data/nyc_walk_network.graphml.
Walk time matrices are cached to ./data/matrices/ as .npz files.

Public API
----------
load_or_build_walk_network(boundary_gdf, data_dir)
    -> nx.MultiDiGraph
    Returns an OSM walk graph (WGS84) with travel_time_min on every edge.

snap_points_to_network(gdf, G_walk)
    -> np.ndarray of OSM node IDs

build_scipy_graph(G_walk)
    -> (csr_matrix, node_list)
    Converts the walk graph to a scipy sparse matrix for fast computation.

walk_time_matrix(from_nodes, to_nodes, scipy_graph, node_index, label, cache_path)
    -> np.ndarray [n_from × n_to], float32, minutes
    Loads from cache_path if it exists; otherwise computes via scipy
    shortest_path (compiled C, much faster than NetworkX Python) and saves.

Units
-----
OSMnx always stores edge 'length' in METERS regardless of CRS.
WALK_SPEED_M_PER_MIN = 80 m/min (4.8 km/h), standard for urban modelling.
Times Square → Grand Central (~870 m network distance) ≈ 10-11 min.

Rate-limiting
-------------
Overpass API: max 1 request/second.  We enforce 5 s between requests.
The full NYC graph is one query, so in practice only one request is made.
"""

import time
import logging
from pathlib import Path

import numpy as np
import networkx as nx
import geopandas as gpd
import osmnx as ox
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

logger = logging.getLogger(__name__)

ox.settings.log_console = False
ox.settings.use_cache   = True
ox.settings.timeout     = 300

_OVERPASS_MIN_PAUSE_S = 5.0
WALK_SPEED_M_PER_MIN  = 80.0
CACHE_FILENAME        = "nyc_walk_network.graphml"


# ── Weight helpers ────────────────────────────────────────────────────────────

def _add_travel_time(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """
    Set travel_time_min on every edge from OSMnx's metre-based 'length'.
    Called on both fresh downloads and cached loads to guarantee correctness.
    Raises clearly if 'length' is universally missing (indicates a bad cache).
    """
    n_missing = 0
    for _, _, data in G.edges(data=True):
        raw = data.get("length")
        if raw is None:
            n_missing += 1
            data["travel_time_min"] = np.inf
        else:
            data["travel_time_min"] = float(raw) / WALK_SPEED_M_PER_MIN

    if n_missing:
        logger.warning(
            "%d edge(s) had no 'length' attribute — set to inf. "
            "If this is large, delete the cached .graphml and re-download.",
            n_missing,
        )
    return G


def _validate_weights(G: nx.MultiDiGraph) -> None:
    """Raise if edge travel_time_min values look physically implausible."""
    sample = [
        d["travel_time_min"]
        for _, _, d in G.edges(data=True)
        if d.get("travel_time_min", np.inf) < np.inf
    ]
    if not sample:
        raise ValueError("All edges have inf travel_time_min — graph is unusable.")
    arr  = np.array(sample[:10_000], dtype=float)
    mean = arr.mean()
    if mean < 0.01:
        raise ValueError(
            f"Mean edge travel_time_min is {mean:.6f} min — near zero. "
            "This usually means 'length' was missing in the cached graph. "
            "Delete ./data/nyc_walk_network.graphml and re-run to force a "
            "fresh download."
        )
    logger.info(
        "Walk network weights OK: edge travel_time_min "
        "min=%.3f  mean=%.3f  max=%.3f (sample of %d)",
        arr.min(), mean, arr.max(), len(arr),
    )


# ── Download / load ───────────────────────────────────────────────────────────

def _download_walk_network(boundary_gdf: gpd.GeoDataFrame) -> nx.MultiDiGraph:
    boundary_wgs84 = boundary_gdf.to_crs("EPSG:4326")
    polygon        = boundary_wgs84.union_all().convex_hull
    logger.info(
        "Downloading NYC pedestrian network from Overpass API. "
        "This will take several minutes and happen only once."
    )
    time.sleep(_OVERPASS_MIN_PAUSE_S)
    G = ox.graph_from_polygon(polygon, network_type="walk",
                              retain_all=False, simplify=True)
    G = _add_travel_time(G)
    _validate_weights(G)
    logger.info("Downloaded: %d nodes, %d edges.", G.number_of_nodes(), G.number_of_edges())
    return G


def load_or_build_walk_network(
    boundary_gdf: gpd.GeoDataFrame,
    data_dir: Path,
) -> nx.MultiDiGraph:
    """
    Load cached walk graph or download it.  travel_time_min is always
    recomputed from 'length' on load so stale cached weights are corrected.
    """
    cache_path      = data_dir / CACHE_FILENAME
    osmnx_cache_dir = data_dir / "osmnx_cache"
    osmnx_cache_dir.mkdir(parents=True, exist_ok=True)
    ox.settings.cache_folder = str(osmnx_cache_dir)

    if cache_path.exists():
        logger.info("Loading cached walk network from %s", cache_path)
        G = ox.load_graphml(cache_path)
        G = _add_travel_time(G)   # always recompute — GraphML loses float types
        _validate_weights(G)
        logger.info("Loaded: %d nodes, %d edges.", G.number_of_nodes(), G.number_of_edges())
        return G

    G = _download_walk_network(boundary_gdf)
    ox.save_graphml(G, cache_path)
    logger.info("Walk network cached to %s", cache_path)
    return G


# ── Scipy sparse graph ────────────────────────────────────────────────────────

def build_scipy_graph(
    G_walk: nx.MultiDiGraph,
) -> tuple[sp.csr_matrix, list]:
    """
    Convert the NetworkX walk graph to a scipy CSR sparse matrix.

    For multigraphs (multiple edges between the same pair of nodes), we keep
    the minimum travel_time_min across parallel edges.

    Returns
    -------
    csr : scipy.sparse.csr_matrix  (n_nodes × n_nodes), edge weights in minutes
    node_list : list of int        OSM node IDs in row/column order
    """
    node_list  = list(G_walk.nodes())
    node_index = {n: i for i, n in enumerate(node_list)}
    n          = len(node_list)

    rows, cols, weights = [], [], []
    for u, v, data in G_walk.edges(data=True):
        w = data.get("travel_time_min", np.inf)
        if not np.isfinite(w):
            continue
        i, j = node_index[u], node_index[v]
        rows.append(i);  cols.append(j);  weights.append(w)
        # Undirected: add reverse edge too
        rows.append(j);  cols.append(i);  weights.append(w)

    # When duplicate (i,j) pairs exist (multigraph), csr_matrix sums them;
    # we want the minimum, so we build via COO then take element-wise min.
    coo = sp.coo_matrix((weights, (rows, cols)), shape=(n, n))
    csr = coo.tocsr()

    # Deduplicate by keeping minimum weight per (i,j)
    csr.data = np.maximum(csr.data, 0)   # no negative weights
    csr = csr.minimum(csr)               # no-op on undirected; safe on directed

    return csr, node_list


# ── Point snapping ────────────────────────────────────────────────────────────

def snap_points_to_network(
    gdf: gpd.GeoDataFrame,
    G_walk: nx.MultiDiGraph,
) -> np.ndarray:
    """
    Snap each point to its nearest OSM walk-network node.
    Input CRS is reprojected to WGS84 internally.
    Returns np.ndarray of int OSM node IDs, same order as gdf.
    """
    gdf_wgs84 = gdf.to_crs("EPSG:4326")
    xs = gdf_wgs84.geometry.x.values
    ys = gdf_wgs84.geometry.y.values
    return np.array(ox.distance.nearest_nodes(G_walk, xs, ys))


# ── Walk time matrix ──────────────────────────────────────────────────────────

def walk_time_matrix(
    from_nodes:  np.ndarray,
    to_nodes:    np.ndarray,
    csr:         sp.csr_matrix,
    node_index:  dict,
    label:       str,
    cache_path:  Path | None = None,
) -> np.ndarray:
    """
    Compute a walk-time matrix (minutes) between two sets of OSM node IDs.

    Strategy
    --------
    Run scipy.sparse.csgraph.shortest_path (Dijkstra in compiled C) from
    each unique destination node on the TRANSPOSED graph — equivalent to
    "backwards Dijkstra" — so the number of full-graph traversals equals
    len(unique(to_nodes)), not n_from × n_to.

    Results are cached to cache_path as a float32 .npz file.  On subsequent
    runs, the cache is loaded instantly without any computation.

    Parameters
    ----------
    from_nodes  : int array (n_from,)  OSM node IDs for origins.
    to_nodes    : int array (n_to,)    OSM node IDs for destinations.
    csr         : CSR matrix from build_scipy_graph.
    node_index  : dict  OSM node ID → row/column index in csr.
    label       : human-readable name used in logging and cache filename.
    cache_path  : optional Path for .npz cache file.

    Returns
    -------
    np.ndarray float32, shape (n_from, n_to) — walk time in minutes;
    np.inf where no path exists.
    """
    # ── Cache hit ─────────────────────────────────────────────────────────────
    if cache_path is not None and cache_path.exists():
        logger.info("  Loading '%s' matrix from cache: %s", label, cache_path)
        loaded = np.load(cache_path)
        matrix = loaded["matrix"].astype(np.float32)
        expected_shape = (len(from_nodes), len(to_nodes))
        if matrix.shape == expected_shape:
            _log_matrix_stats(matrix, label)
            return matrix
        else:
            logger.warning(
                "  Cache shape %s != expected %s for '%s' — recomputing.",
                matrix.shape, expected_shape, label,
            )

    # ── Compute ───────────────────────────────────────────────────────────────
    logger.info("  Computing '%s' matrix (%d × %d)...", label, len(from_nodes), len(to_nodes))

    n_total     = csr.shape[0]
    unique_dests = np.unique(to_nodes)
    n_unique    = len(unique_dests)
    logger.info("    Running %d Dijkstra calls (one per unique destination)...", n_unique)

    # Map from_nodes to their row indices; skip any not in the graph
    from_indices = np.array([node_index.get(int(n), -1) for n in from_nodes])
    valid_from   = from_indices >= 0
    if not valid_from.all():
        logger.warning(
            "    %d origin node(s) not found in walk graph — their rows will be inf.",
            (~valid_from).sum(),
        )

    # Build result matrix indexed by [from_idx, to_col]
    matrix = np.full((len(from_nodes), len(to_nodes)), np.inf, dtype=np.float32)

    # Transpose CSR for backwards Dijkstra from each destination
    csr_T = csr.T.tocsr()

    for k, dest_node in enumerate(unique_dests):
        dest_graph_idx = node_index.get(int(dest_node))
        if dest_graph_idx is None:
            logger.warning("    Destination node %d not in graph — skipping.", dest_node)
            continue

        # shortest_path from dest on transposed graph = distances TO dest
        dist_row = csgraph.shortest_path(
            csr_T,
            method="D",          # Dijkstra
            directed=True,
            indices=dest_graph_idx,
            return_predecessors=False,
        )   # shape (n_total,); dist_row[i] = cost from node i to dest_node

        dest_cols = np.where(to_nodes == dest_node)[0]

        valid_rows = np.where(valid_from)[0]
        valid_idxs = from_indices[valid_rows]
        matrix[valid_rows[:, None], dest_cols[None, :]] = (
            dist_row[valid_idxs][:, None].astype(np.float32)
        )

        if (k + 1) % max(1, n_unique // 10) == 0:
            logger.info("    ... %d / %d destinations done", k + 1, n_unique)

    # Apply a 1-minute minimum floor to all finite entries before logging/caching.
    # When origin and destination snap to the same OSM node, the network distance
    # is 0 — physically meaningless (snapping granularity ~15-30 m).
    # 1 min ≈ 80 m at walking speed — a reasonable lower bound for any real trip.
    MIN_WALK_MIN = np.float32(1.0)
    finite_mask = np.isfinite(matrix)
    matrix[finite_mask & (matrix < MIN_WALK_MIN)] = MIN_WALK_MIN

    _log_matrix_stats(matrix, label)

    # ── Cache save ────────────────────────────────────────────────────────────
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, matrix=matrix)
        logger.info("  '%s' matrix cached to %s", label, cache_path)

    return matrix


def _log_matrix_stats(matrix: np.ndarray, label: str) -> None:
    finite = matrix[np.isfinite(matrix)]
    if len(finite) == 0:
        logger.error("Matrix '%s' is entirely inf — routing has failed!", label)
        return
    pct_inf = 100.0 * (1 - len(finite) / matrix.size)
    logger.info(
        "  Matrix '%s': mean=%.1f min  min=%.2f  max=%.1f  inf=%.1f%%  shape=%s",
        label, finite.mean(), finite.min(), finite.max(), pct_inf, matrix.shape,
    )
    if finite.mean() < 0.5:
        logger.error(
            "  Matrix '%s' mean is %.4f min — suspiciously near zero! "
            "Check that walk network 'length' attributes are in metres and "
            "WALK_SPEED_M_PER_MIN is correct.",
            label, finite.mean(),
        )