"""Download and parse public data sources: OPSD load data and Open-Meteo weather."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
USER_AGENT = "energy-demand-forecaster/0.1"


def download_file(url: str, dest: str | Path, chunk_size: int = 1 << 20) -> Path:
    """Stream ``url`` to ``dest``. Skips the download if ``dest`` already exists."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(chunk_size):
            f.write(chunk)
    tmp.replace(dest)
    return dest


def parse_opsd(source: Any, country: str = "DE") -> pd.DataFrame:
    """Extract ``timestamp`` (UTC) and ``demand`` (MW) for one country from the OPSD CSV.

    ``source`` is anything ``pandas.read_csv`` accepts (path or buffer). Leading and
    trailing rows without a load value are dropped; gaps in between are kept.
    """
    load_col = f"{country}_load_actual_entsoe_transparency"
    df = pd.read_csv(source, usecols=["utc_timestamp", load_col])
    df = df.rename(columns={"utc_timestamp": "timestamp", load_col: "demand"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    valid = df["demand"].notna()
    if not valid.any():
        raise ValueError(f"No load values found for country {country!r}")
    first, last = valid.idxmax(), valid[::-1].idxmax()
    return df.loc[first:last].reset_index(drop=True)


def fetch_json(url: str, params: Mapping[str, Any], retries: int = 4, backoff: float = 5.0) -> dict:
    """GET ``url`` with query ``params`` and parse JSON, retrying on network errors."""
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == retries:
                raise
            time.sleep(backoff * 2**attempt)
    raise AssertionError("unreachable")


def parse_open_meteo(payload: Mapping[str, Any], variables: Iterable[str]) -> pd.DataFrame:
    """Turn an Open-Meteo hourly response (requested with timezone=UTC) into a DataFrame."""
    hourly = payload["hourly"]
    index = pd.DatetimeIndex(pd.to_datetime(hourly["time"])).tz_localize("UTC")
    data = {v: hourly[v] for v in variables}
    return pd.DataFrame(data, index=index.rename("timestamp"))


def fetch_weather(
    cities: Mapping[str, Mapping[str, float]],
    start: pd.Timestamp,
    end: pd.Timestamp,
    variables: Iterable[str],
) -> pd.DataFrame:
    """Fetch hourly weather for each city in yearly chunks and average across cities."""
    variables = list(variables)
    frames = []
    for coords in cities.values():
        for year in range(start.year, end.year + 1):
            chunk_start = max(start, pd.Timestamp(f"{year}-01-01", tz="UTC"))
            chunk_end = min(end, pd.Timestamp(f"{year}-12-31 23:00", tz="UTC"))
            payload = fetch_json(
                OPEN_METEO_URL,
                {
                    "latitude": coords["lat"],
                    "longitude": coords["lon"],
                    "start_date": chunk_start.strftime("%Y-%m-%d"),
                    "end_date": chunk_end.strftime("%Y-%m-%d"),
                    "hourly": ",".join(variables),
                    "timezone": "UTC",
                },
            )
            frames.append(parse_open_meteo(payload, variables))
    return pd.concat(frames).groupby(level=0).mean().sort_index()
