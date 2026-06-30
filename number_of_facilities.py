import pandas as pd

PCP_FILE = (
    "data/Health_Facility_Certification_Information_20260618.csv"
)

NYC_COUNTIES = [
    "Bronx",
    "Kings",
    "New York",
    "Queens",
    "Richmond"
]

PRIMARY_CARE_DESCRIPTION = "Medical Services - Primary Care"

##############################################################################
# LOAD FILE
##############################################################################

df = pd.read_csv(
    PCP_FILE,
    dtype=str,
    low_memory=False
)

print(f"Total rows: {len(df):,}")

##############################################################################
# NYC FACILITIES
##############################################################################

nyc = df[
    df["County"].isin(NYC_COUNTIES)
].copy()

print(f"NYC rows: {len(nyc):,}")

##############################################################################
# PRIMARY CARE FACILITIES
##############################################################################

pcp = nyc[
    nyc["Attribute Value"] ==
    PRIMARY_CARE_DESCRIPTION
].copy()

print(f"NYC primary care rows: {len(pcp):,}")

##############################################################################
# COUNTY BREAKDOWN
##############################################################################

print("\nFacilities by county:")
print(
    pcp["County"]
    .value_counts()
    .sort_index()
)

##############################################################################
# IDENTIFY FACILITY NAME COLUMN
##############################################################################

print("\nColumns:")
print(df.columns.tolist())

##############################################################################
# TRY COMMON NAME COLUMNS
##############################################################################

possible_name_cols = [
    "Facility Name",
    "Facility_Name",
    "FacilityName",
    "Operating Name",
    "Provider Name",
    "Business Name",
    "Name"
]

name_col = next(
    (
        c
        for c in possible_name_cols
        if c in pcp.columns
    ),
    None
)

if name_col is None:
    print(
        "\nCould not automatically determine "
        "facility name column."
    )
else:
    print(
        f"\nUsing facility name column: {name_col}"
    )

    unique_names = (
        pcp[name_col]
        .dropna()
        .str.strip()
        .nunique()
    )

    print(
        f"Unique facility names: "
        f"{unique_names:,}"
    )

    searches = (
        pcp[[name_col, "County"]]
        .dropna()
        .drop_duplicates()
    )

    print(
        f"Unique name/county combinations: "
        f"{len(searches):,}"
    )

    print("\nSample searches:")
    print(
        searches
        .head(20)
        .to_string(index=False)
    )