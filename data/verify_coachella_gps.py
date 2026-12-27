"""Verify or reproduce the USGS Coachella Valley GPS table fixture."""

import argparse
import csv
import hashlib
import io
import re
from decimal import Decimal
from html import unescape
from pathlib import Path


SOURCE_SHA256 = "30cfb8df8ac680a9ad385697cfdc8a2d635d83abffdbdba5e2fe2cffd9f73552"
DATA_FILE = Path(__file__).with_name("usgs_coachella_gps.csv")
YEARS = ("1996", "1998", "2000", "2005")
FIELDS = (
    "station_id",
    "epoch_year",
    "reference_epoch_year",
    "ellipsoid_height_m",
    "height_change_up_mm",
    "subsidence_down_mm",
)


def extract_html(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("USGS Table 1 snapshot SHA-256 mismatch")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    for row in re.findall(r"<tr>(.*?)</tr>", raw.decode("utf-8"), flags=re.DOTALL):
        matches = re.findall(r"<td[^>]*?>([^<]*)</td>|(<td/>)", row)
        if not matches:
            continue
        cells = [unescape(value).replace("–", "-").replace("—", "") for value, _ in matches]
        if len(cells) != 18:
            raise ValueError(f"Unexpected USGS Table 1 row width at {cells[0]}")
        heights = cells[4:8]
        changes = cells[9:13]
        reference = next(year for year, height in zip(YEARS, heights) if height)
        for year, height, change in zip(YEARS, heights, changes):
            down = -int(change) if change else ""
            writer.writerow((cells[0], year, reference, height, change, down))
    return output.getvalue().encode("utf-8")


def verify(data):
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    if tuple(next(reader, ())) != FIELDS:
        raise ValueError("Unexpected CSV header")
    stations = {}
    for station, year, reference, height, up, down in reader:
        rows = stations.setdefault(station, {})
        if year in rows:
            raise ValueError(f"Duplicate station and epoch: {station}/{year}")
        rows[year] = (reference, height, up, down)

    n_observed = 0
    for station, rows in stations.items():
        if tuple(rows) != YEARS:
            raise ValueError(f"Unexpected epochs at {station}")
        reference = next(year for year in YEARS if rows[year][1])
        first_height = Decimal(rows[reference][1])
        for year, (base, height, up, down) in rows.items():
            if base != reference or bool(height) != bool(up) or bool(up) != bool(down):
                raise ValueError(f"Inconsistent reference or missing values: {station}/{year}")
            if height:
                up_expected = (Decimal(height) - first_height) * 1000
                if int(up) != up_expected or int(down) != -int(up):
                    raise ValueError(f"Height difference, units, or sign: {station}/{year}")
                n_observed += 1

    n_missing = len(stations) * len(YEARS) - n_observed
    if (len(stations), n_observed, n_missing) != (24, 75, 21):
        raise ValueError("Unexpected station, observation, or missing-value count")
    if stations["DUNE"]["2005"] != ("1996", "-17.436", "-82", "82"):
        raise ValueError("DUNE/2005 differs from the USGS control row")
    if stations["C132"]["1996"] != ("1998", "", "", ""):
        raise ValueError("C132/1996 should be missing with first observation in 1998")
    print(f"PASS: {len(stations)} stations, {n_observed} observations, {n_missing} missing epochs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Local copy of the USGS Table 1 HTML")
    parser.add_argument("--csv", type=Path, default=DATA_FILE, help="CSV to verify")
    parser.add_argument("--rebuild", type=Path, help="Save a reproduced CSV to a new file")
    args = parser.parse_args()
    if args.rebuild is not None and args.html is None:
        parser.error("--rebuild requires --html")
    try:
        if args.rebuild is not None:
            data = extract_html(args.html)
            verify(data)
            with args.rebuild.open("xb") as target:
                target.write(data)
        else:
            data = args.csv.read_bytes()
            if args.html is not None and extract_html(args.html) != data:
                raise ValueError("CSV differs from the pinned USGS source extraction")
            verify(data)
    except (OSError, ValueError, ArithmeticError, KeyError, StopIteration) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
