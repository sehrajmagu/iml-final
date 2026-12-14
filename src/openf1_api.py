"""Throttled web requests with every response cached on disk.

A response is saved to cache/ the first time, so reruns are offline.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from src import config

BASE_URL = "https://api.openf1.org/v1"
CACHE_DIR = config.CACHE_DIR / "openf1"
SECONDS_BETWEEN_CALLS = 2.1  # stays below 30 requests per minute
MAX_RETRIES = 5


def fetch(endpoint, **params):
    """Return the list of OpenF1 records for one query."""
    query = urllib.parse.urlencode(params)
    name = "_".join([endpoint, *(str(v).replace(" ", "-") for v in params.values())])
    return get_json(f"{BASE_URL}/{endpoint}?{query}", CACHE_DIR / f"{name}.json")


def official_results(year, rnd):
    """Return the official race results from Jolpica, one row per driver.

    FastF1 takes its results from Jolpica too, so this is the same source as 2022.
    """
    data = get_json(f"https://api.jolpi.ca/ergast/f1/{year}/{rnd}/results.json",
                    config.CACHE_DIR / "jolpica" / f"results_{year}_{rnd}.json")
    rows = data["MRData"]["RaceTable"]["Races"][0]["Results"]
    return pd.DataFrame({
        "Abbreviation": [r["Driver"]["code"] for r in rows],
        "official_position": [int(r["position"]) for r in rows],
        "official_grid": [float(r["grid"]) for r in rows],  # 0 = pit lane start
    })


def get_json(url, cache_file):
    """Return the JSON at a URL, from the cache file if it exists."""
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    for attempt in range(MAX_RETRIES + 1):
        time.sleep(SECONDS_BETWEEN_CALLS * 2**attempt)  # longer after a failure
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                records = json.loads(r.read())
            break
        except urllib.error.HTTPError as error:
            # OpenF1 answers 404 "No results found." when it has no such data.
            if error.code == 404 and b"No results found" in error.read():
                records = []
                break
            # 429 = too many requests, 5xx = server trouble: wait and retry.
            if (error.code != 429 and error.code < 500) or attempt == MAX_RETRIES:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == MAX_RETRIES:
                raise

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(records))
    return records
