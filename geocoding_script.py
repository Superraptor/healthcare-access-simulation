"""
Build a geocoding cache for NYC primary care providers
from the NPPES dissemination ZIP.

Outputs:
    output/nppes_geocode_cache.csv

This script is intentionally conservative and follows
Nominatim usage guidelines:

https://operations.osmfoundation.org/policies/nominatim/
"""

import os
import time
import zipfile
import pandas as pd
from tqdm import tqdm
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

##############################################################################
# FILES
##############################################################################

NPPES_ZIP = (
    "data/NPPES_Data_Dissemination_June_2026_V2.zip"
)

CACHE_FILE = (
    "output/nppes_geocode_cache.csv"
)

##############################################################################
# FILTERS
##############################################################################

PRIMARY_CARE_TAXONOMIES = {
    "207Q00000X",   # Family Medicine
    "207R00000X",   # Internal Medicine
    "208D00000X",   # General Practice
    "261QP2300X"    # Clinic/Center - Primary Care
}

##############################################################################
# NOMINATIM SETTINGS
##############################################################################

USER_AGENT = (
    "nyc_healthcare_access_study_nppes_data_coding"
    "contact: Clair.Kronk@mountsinai.org"
)

MIN_DELAY_SECONDS = 2
SAVE_EVERY = 10

##############################################################################
# LOAD CACHE
##############################################################################

if os.path.exists(CACHE_FILE):

    cache = pd.read_csv(
        CACHE_FILE,
        dtype=str
    )

    print(
        f"Loaded "
        f"{len(cache):,} "
        f"cached addresses."
    )

else:

    cache = pd.DataFrame(
        columns=[
            "address",
            "latitude",
            "longitude",
            "status"
        ]
    )

cache_addresses = set(
    cache["address"]
)

##############################################################################
# OPEN NPPES
##############################################################################

print("Opening NPPES ZIP...")

with zipfile.ZipFile(
        NPPES_ZIP) as z:

    files = z.namelist()

    data_file = next(
        f
        for f in files
        if (
            f.startswith(
                "npidata_pfile"
            )
            and
            not f.endswith(
                "_fileheader.csv"
            )
        )
    )

    header_file = next(
        f
        for f in files
        if f.endswith(
            "_fileheader.csv"
        )
    )

    ##########################################################################
    # LOAD HEADERS
    ##########################################################################

    with z.open(header_file) as f:

        raw = (
            f.read()
            .decode(
                "utf-8",
                errors="replace"
            )
            .strip()
        )

    if "\n" not in raw:

        headers = [
            h.strip().replace('"','')
            for h in raw.split(",")
            if h.strip()
        ]

    else:

        lines = raw.splitlines()

        if (
            len(lines) == 1
            and
            "," in lines[0]
        ):

            headers = [
                h.strip().replace('"','')
                for h in lines[0].split(",")
                if h.strip()
            ]

        else:

            headers = [
                line.strip().replace('"','')
                for line in lines
                if line.strip()
            ]

    print(
        f"{len(headers):,} "
        "headers loaded."
    )

    ##########################################################################
    # EXTRACT UNIQUE ADDRESSES
    ##########################################################################

    addresses = set()

    with z.open(data_file) as f:

        reader = pd.read_csv(
            f,
            names=headers,
            header=None,
            dtype=str,
            chunksize=100000,
            low_memory=False
        )

        for chunk in tqdm(
                reader,
                desc="Reading NPPES"):

            ##################################################################
            # NY ONLY
            ##################################################################

            state_col = (
                "Provider Business Practice Location Address State Name"
            )

            if state_col not in chunk.columns:
                continue

            chunk = chunk[
                chunk[state_col] == "NY"
            ]

            if chunk.empty:
                continue

            ##################################################################
            # ORGANIZATIONS ONLY
            ##################################################################

            org_col = (
                "Provider Organization Name (Legal Business Name)"
            )

            if org_col not in chunk.columns:
                continue

            chunk = chunk[
                chunk[org_col].notna()
            ]

            if chunk.empty:
                continue

            ##################################################################
            # PRIMARY CARE ONLY
            ##################################################################

            taxonomy_cols = [
                c
                for c in chunk.columns
                if (
                    "Healthcare Provider Taxonomy Code"
                ) in c
            ]

            if taxonomy_cols:

                keep = (
                    chunk[
                        taxonomy_cols
                    ]
                    .isin(
                        PRIMARY_CARE_TAXONOMIES
                    )
                    .any(axis=1)
                )

                chunk = chunk[
                    keep
                ]

            if chunk.empty:
                continue

            ##########################################################################
            # BUILD ADDRESSES
            ##########################################################################

            for row in chunk.to_dict(
                    orient="records"):

                pieces = []

                ######################################################################
                # ZIP-5 ONLY
                ######################################################################

                zipcode = row.get(
                    "Provider Business Practice Location Address Postal Code"
                )

                if pd.notna(zipcode):

                    zipcode = (
                        "".join(
                            c
                            for c in str(zipcode).strip()
                            if c.isdigit()
                        )[:5]
                    )

                    if not zipcode:
                        zipcode = None

                else:
                    zipcode = None

                ######################################################################
                # BUILD ADDRESS
                #
                # Intentionally omit:
                #   Provider Second Line Business Practice Location Address
                #
                # Suite numbers, floors, departments, etc. tend to reduce
                # Nominatim match rates while usually pointing to the same building.
                ######################################################################

                fields = [
                    row.get(
                        "Provider First Line Business Practice Location Address"
                    ),
                    row.get(
                        "Provider Business Practice Location Address City Name"
                    ),
                    row.get(
                        "Provider Business Practice Location Address State Name"
                    ),
                    zipcode
                ]

                for value in fields:

                    if pd.isna(value):
                        continue

                    value = str(value).strip()

                    if value:
                        pieces.append(value)

                if not pieces:
                    continue

                address = ", ".join(pieces)

                addresses.add(address)

##############################################################################
# DETERMINE WHAT STILL NEEDS GEOCODING
##############################################################################

addresses = sorted(
    addresses
)

remaining = [
    a
    for a in addresses
    if a not in cache_addresses
]

print(
    f"\n"
    f"{len(addresses):,} "
    f"unique addresses found."
)

print(
    f"{len(cache_addresses):,} "
    f"already cached."
)

print(
    f"{len(remaining):,} "
    f"remaining to geocode."
)

if not remaining:

    print(
        "\nCache already complete."
    )
    raise SystemExit

##############################################################################
# GEOCODER
##############################################################################

geolocator = Nominatim(
    user_agent=USER_AGENT
)

geocode = RateLimiter(
    geolocator.geocode,
    min_delay_seconds=MIN_DELAY_SECONDS
)

##############################################################################
# GEOCODE
##############################################################################

new_rows = []

for i, address in enumerate(
        tqdm(
            remaining,
            desc="Geocoding"
        ),
        start=1):

    try:

        result = geocode(
            address
        )

        if result:

            row = {
                "address":
                    address,
                "latitude":
                    result.latitude,
                "longitude":
                    result.longitude,
                "status":
                    "success"
            }

        else:

            row = {
                "address":
                    address,
                "latitude":
                    None,
                "longitude":
                    None,
                "status":
                    "not_found"
            }

    except Exception:

        row = {
            "address":
                address,
            "latitude":
                None,
            "longitude":
                None,
            "status":
                "error"
        }

    new_rows.append(
        row
    )

    ##########################################################################
    # CHECKPOINT OFTEN
    ##########################################################################

    if (
        i % SAVE_EVERY == 0
        or
        i == len(remaining)
    ):

        cache = pd.concat(
            [
                cache,
                pd.DataFrame(
                    new_rows
                )
            ],
            ignore_index=True
        )

        cache = (
            cache
            .drop_duplicates(
                subset="address",
                keep="last"
            )
        )

        cache.to_csv(
            CACHE_FILE,
            index=False
        )

        print(
            f"Checkpoint saved "
            f"({len(cache):,} "
            f"addresses cached)."
        )

        new_rows = []

##############################################################################
# DONE
##############################################################################

print(
    "\nFinished."
)

print(
    f"Cache written to:\n"
    f"{CACHE_FILE}"
)