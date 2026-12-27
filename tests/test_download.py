import io

import pandas as pd
import pytest

from energy_demand_forecaster.data.download import parse_open_meteo, parse_opsd

OPSD_SAMPLE = """\
utc_timestamp,cet_cest_timestamp,DE_load_actual_entsoe_transparency,FR_load_actual_entsoe_transparency
2014-12-31T23:00:00Z,2015-01-01T00:00:00+0100,,60000
2015-01-01T00:00:00Z,2015-01-01T01:00:00+0100,41000,61000
2015-01-01T01:00:00Z,2015-01-01T02:00:00+0100,,62000
2015-01-01T02:00:00Z,2015-01-01T03:00:00+0100,40000,63000
2015-01-01T03:00:00Z,2015-01-01T04:00:00+0100,,64000
"""


def test_parse_opsd_trims_edges_keeps_inner_gaps():
    df = parse_opsd(io.StringIO(OPSD_SAMPLE), country="DE")
    assert list(df.columns) == ["timestamp", "demand"]
    assert len(df) == 3
    assert df["timestamp"].iloc[0] == pd.Timestamp("2015-01-01 00:00", tz="UTC")
    assert df["demand"].isna().sum() == 1


def test_parse_opsd_unknown_country():
    with pytest.raises(ValueError):
        parse_opsd(io.StringIO(OPSD_SAMPLE), country="XX")


def test_parse_open_meteo():
    payload = {
        "hourly": {
            "time": ["2015-01-01T00:00", "2015-01-01T01:00"],
            "temperature_2m": [1.5, 2.0],
            "wind_speed_10m": [10.0, 12.0],
        }
    }
    df = parse_open_meteo(payload, ["temperature_2m", "wind_speed_10m"])
    assert df.index.tz is not None and str(df.index.tz) == "UTC"
    assert df.index.name == "timestamp"
    assert df["temperature_2m"].tolist() == [1.5, 2.0]
