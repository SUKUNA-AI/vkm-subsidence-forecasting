"""Build a standalone HTML report from the public synthetic pipeline export."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def label(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[\w .+−()–-]{1,80}", value) or not value.strip():
        raise ValueError(f"{field}: expected a short display label")
    return value


def number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field}: expected a finite number")
    return value


def chart_data(document):
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int:
        raise ValueError("Missing export schema version")
    if document["schema_version"] != 1 or document.get("synthetic") is not True:
        raise ValueError("Expected schema_version=1 and synthetic=true")
    expected_units = {"settlement": "mm", "coordinates": "m", "time": "years"}
    if document.get("units") != expected_units:
        raise ValueError(f"Expected units {expected_units}")
    horizons = document["horizons"]
    if not isinstance(horizons, list) or len(horizons) != 2:
        raise ValueError("Expected exactly two forecast horizons")

    result = []
    for horizon in horizons:
        if not isinstance(horizon, dict):
            raise ValueError("Each horizon must be an object")
        years = number(horizon["years"], "years")
        if years <= 0:
            raise ValueError("A forecast horizon must be positive")
        samples = {}
        markers = set()
        rows = horizon["rows"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("Each horizon must contain one or more result rows")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Each result row must be an object")
            sample = label(row["sample_id"], "sample_id")
            marker = label(row["marker"], "marker")
            if (sample, marker) in markers:
                raise ValueError(f"Duplicate marker {marker!r} in profile {sample!r}")
            markers.add((sample, marker))
            samples.setdefault(sample, []).append({
                "marker": marker,
                "distance": number(row["distance_m"], "distance_m"),
                "observed": number(row["observed_mm"], "observed_mm"),
                "baseline": number(row["baseline_mm"], "baseline_mm"),
                "network": number(row["network_mm"], "network_mm"),
            })
        result.append({
            "years": years,
            "profiles": [
                {"id": sample, "rows": sorted(sample_rows, key=lambda row: row["distance"])}
                for sample, sample_rows in sorted(samples.items())
            ],
        })
    if result[0]["years"] == result[1]["years"]:
        raise ValueError("Expected two distinct forecast horizons")
    return sorted(result, key=lambda horizon: horizon["years"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="public synthetic demo.json from the pipeline")
    parser.add_argument("output", nargs="?", type=Path, default=Path(__file__).with_name("index.html"))
    args = parser.parse_args()
    if args.export.resolve() == args.output.resolve():
        parser.error("The export and HTML output must be different files")
    try:
        source = args.export.read_bytes()
        data = {"horizons": chart_data(json.loads(source)), "sha256": hashlib.sha256(source).hexdigest()}
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        template = Path(__file__).with_name("demo.template.html").read_text(encoding="utf-8")
        if template.count("__DEMO_DATA__") != 1:
            raise ValueError("The template must contain exactly one data placeholder")
        args.output.write_bytes(template.replace("__DEMO_DATA__", payload).encode("utf-8"))
    except (OSError, KeyError, ValueError, OverflowError) as error:
        parser.exit(1, f"Unable to build demo: {error}\n")


if __name__ == "__main__":
    main()
