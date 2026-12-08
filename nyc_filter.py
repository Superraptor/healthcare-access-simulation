#!/usr/bin/env python3

import argparse
import geopandas as gpd
import pandas as pd


def filter_points_in_nyc(
    csv_file,
    boundary_file="./data/Borough_Boundaries_20260618.geojson",
    lat_col="latitude",
    lon_col="longitude",
    output_file="points_in_nyc.csv",
):
    """
    Filter a CSV of latitude/longitude points to only those within
    the NYC boundary.
    """

    # Read CSV
    df = pd.read_csv(csv_file)

    # Ensure required columns exist
    for col in [lat_col, lon_col]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: '{col}'")

    # Remove rows with missing coordinates
    df = df.dropna(subset=[lat_col, lon_col])

    # Create GeoDataFrame from latitude/longitude
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs="EPSG:4326",
    )

    # Read NYC boundary
    nyc = gpd.read_file(boundary_file)

    # Ensure CRS matches
    nyc = nyc.to_crs(gdf.crs)

    # Merge all polygons into one geometry
    nyc_union = nyc.unary_union

    # Keep only points inside NYC
    inside = gdf[gdf.within(nyc_union)].copy()

    # Remove geometry column for CSV output
    inside.drop(columns="geometry").to_csv(output_file, index=False)

    print(f"Total points: {len(gdf):,}")
    print(f"Inside NYC:  {len(inside):,}")
    print(f"Outside NYC: {len(gdf) - len(inside):,}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Filter CSV points to those within New York City."
    )

    parser.add_argument("csv_file", help="Input CSV containing latitude/longitude.")
    parser.add_argument(
        "--boundary",
        default="./data/Borough_Boundaries_20260618.geojson",
        help="NYC boundary GeoJSON.",
    )
    parser.add_argument(
        "--lat",
        default="latitude",
        help="Latitude column name.",
    )
    parser.add_argument(
        "--lon",
        default="longitude",
        help="Longitude column name.",
    )
    parser.add_argument(
        "--output",
        default="points_in_nyc.csv",
        help="Output CSV filename.",
    )

    args = parser.parse_args()

    filter_points_in_nyc(
        args.csv_file,
        boundary_file=args.boundary,
        lat_col=args.lat,
        lon_col=args.lon,
        output_file=args.output,
    )