"""Independent synthetic contract for the SKRU-1 calendar importer. No mine data."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest
from shapely.geometry import box


@pytest.fixture(scope="module")
def mh():
    path = Path(__file__).resolve().parents[2] / "scripts/build_skru1_mine_history.py"
    spec = importlib.util.spec_from_file_location("synthetic_calendar", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def row(row_id="A", label="блок 877", start="1950", end="1959", precision="YEAR", **extra):
    record = dict(row_id=row_id, object_as_printed=label, object_id="TEST:BLK:877", seam="КрII",
                  event="MINING_PERIOD", date_start_iso=start, date_end_iso=end,
                  date_start_as_printed=start, date_end_as_printed=end, precision=precision,
                  method_as_printed="", chamber_width_m="", pillar_width_m="", extracted_height_m="",
                  extraction_ratio="", backfill_ratio="", site_norm="SKRU1", status="FACT",
                  source_id="VKM-SRC-999", page_id="VKM-SRC-999:p0001", locator="synthetic",
                  planned_or_actual="ACTUAL", note="")
    record.update(extra)
    return record


def build(mh, path, *rows, aliases=False):
    with (path / "skru1_mining_calendar_20261010.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    records = mh.load_calendar(path)
    region = dict(id="TEST-AREA", geom=box(0, 0, 10, 4), label="877", parent="", props={})
    index = {"BLK:877": [region]}
    result = mh.build_units(records, {} if aliases else index, [region], {}, aliases=index if aliases else {})
    doc = path / "world.json"
    assert not mh.build_worldspec(result, doc)["errors"]
    world = json.loads(doc.read_bytes())
    mh.write_csv(path / "evidence.csv", records, mh.EV_COLS)
    mh.write_csv(path / "units.csv", [u for u, _ in result], mh.UNIT_COLS)
    return records, [(u, g) for u, g in result if u["evidence_ids"]], world


@pytest.mark.parametrize("precision", ["DECADE", "PART_OF_DECADE", "BOUND"])
def test_period_bounds_survive_without_invented_activity(mh, tmp_path, precision):
    records, units, world = build(mh, tmp_path, row(precision=precision))
    assert not world["events"]
    assert records[0]["precision"] == precision
    assert records[0]["object_id"] == "TEST:BLK:877"
    assert [r["kind"] for r in mh.timing_records(records)] == ["BOUND"]
    u, _ = units[0]
    assert (u["mining_start_min"], u["mining_end_max"]) == (1950, 1959)
    assert not u["mining_core"]
    assert precision in world["mining_objects"][0]["notes"]
    assert mh.read_csv(tmp_path / "evidence.csv")[0]["precision"] == precision


@pytest.mark.parametrize("aliases", [False, True])
def test_parent_and_distinct_parts_are_separate(mh, tmp_path, aliases):
    records, units, world = build(mh, tmp_path, row("N", "северная часть 877 блока", precision="DECADE"),
                                  row("S", "южная часть 877 блока", precision="PART_OF_DECADE"),
                                  row("U", start="", end="", precision="UNKNOWN"), aliases=aliases)
    assert len(units) == 3
    assert len({u["unit_id"] for u, _ in units}) == 3
    assert not world["events"]
    assert "PARTIAL_EXTENT" in records[0]["object_flags"]
    assert "PARTIAL_EXTENT" in mh.normalize_objects("южная часть 2-й восточной панели (2ВП)")[1]
    assert "PARTIAL_EXTENT" not in mh.normalize_objects("2-я восточная панель")[1]
    parent, = [u for u, _ in units if u["object_key"] == "BLK:877"]
    assert parent["timing_class"] == "TEXT_UNDATED"
    assert not parent["mining_start_min"] and not parent["mining_end_max"]
    for part, geom in [(u, g) for u, g in units if u["extent_scope"] == "PARTIAL"]:
        assert part["parent_object_key"] == "BLK:877"
        assert not part["plan_region_ids"] and geom is None
        obj, = [o for o in world["mining_objects"] if o["id"] == part["unit_id"]]
        assert obj.get("geometry_ref") is None
        assert obj["parent_object"] == parent["unit_id"]
    assert len([u for u in mh.read_csv(tmp_path / "units.csv") if u["extent_scope"] == "PARTIAL"]) == 2


def test_partial_date_is_not_attached_to_the_parent(mh, tmp_path):
    _, units, world = build(mh, tmp_path, row("P", "северная часть 877 блока"))
    part, geom = units[0]
    assert geom is None
    assert part["extent_scope"] == "PARTIAL"
    assert world["events"][0]["objects"] == [part["unit_id"]]
    assert not world["mining_objects"][0].get("geometry_ref")


@pytest.mark.parametrize("start,end,precision,poa,status", [
    ("", "", "UNKNOWN", "ACTUAL", "FACT"),
    ("1951", "1951", "UNKNOWN", "ACTUAL", "FACT"),
    ("1951", "1951", "", "ACTUAL", "FACT"),
    ("1951", "1951", "BOUND", "ACTUAL", "FACT"),
    ("1951", "1951", "YEAR", "UNKNOWN", "FACT"),
    ("1951", "1951", "YEAR", "PLANNED", "FACT"),
    ("1951", "1951", "ASSUMPTION", "ACTUAL", "FACT"),
    ("1951", "1951", "YEAR", "ACTUAL", "MODEL_CHOICE"),
])
def test_empty_or_conditional_year_is_not_a_fact(mh, tmp_path, start, end, precision, poa, status):
    r = row(start=start, end=end, precision=precision, planned_or_actual=poa, status=status,
            date_start_as_printed="год публикации 2001")
    _, units, world = build(mh, tmp_path, r)
    assert not world["events"]
    assert not units[0][0]["mining_core"]
    if precision in ("", "UNKNOWN", "ASSUMPTION"):
        assert not units[0][0]["mining_start_min"]
        assert not units[0][0]["mining_end_max"]


@pytest.mark.parametrize("precision,start,end", [
    ("UNKNOWN", "", ""), ("DECADE", "1960", "1969"), ("BOUND", "1964", "1964"),
    ("PART_OF_DECADE", "1960", "1963")])
def test_lag_or_coarse_fill_does_not_create_dated_fill(mh, tmp_path, precision, start, end):
    fill = row("F", start=start, end=end, precision=precision, event="BACKFILL_PERIOD",
               method_as_printed="сухая закладка, средняя задержка 1,5 года")
    _, units, world = build(mh, tmp_path, row(), fill)
    assert len(world["events"]) == 1
    assert "EXTRACTION" in world["events"][0]["id"]
    assert world["events"][0]["time"]["precision"] == "year"
    assert "сухая" in units[0][0]["backfill_type"]


def test_inexact_bounds_do_not_expand_an_exact_period(mh, tmp_path):
    _, units, world = build(mh, tmp_path, row("C", precision="DECADE"), row("Y", start="1952", end="1953"))
    assert units[0][0]["mining_core"] == "1952–1953"
    assert len(world["events"]) == 1
    assert world["events"][0]["time"]["event_date"] == "1952-01-01"
    assert world["events"][0]["time"]["event_date_end"] == "1953-12-31"


@pytest.mark.parametrize("event,precision,lo,hi,expected", [
    ("BACKFILL_START", "PART_OF_DECADE", "1940", "1943", (1940, 1943, None, None)),
    ("MINING_START", "BOUND", "1940", "1943", (1940, 1943, None, None)),
    ("MINING_START", "BOUND", "", "1943", (None, 1943, None, None)),
    ("MINING_END", "BOUND", "", "2026", (None, None, None, 2026)),
    ("MINING_END", "BOUND", "1940", "1943", (None, None, 1940, 1943)),
    ("MINING_END", "BOUND", "1940", "", (None, None, 1940, None)),
    ("BACKFILL_END", "BOUND", "", "1991", (None, None, None, 1991)),
    ("BACKFILL_PERIOD", "BOUND", "", "1991", (None, 1991, None, 1991)),
    ("MINING_PERIOD", "PART_OF_DECADE", "1940", "", (1940, None, 1940, None)),
    ("MINING_PERIOD", "UNKNOWN", "", "", (None, None, None, None)),
    ("OTHER", "UNKNOWN", "", "", (None, None, None, None)),
    ("OTHER", "BOUND", "", "2012", (None, None, None, None)),
])
def test_original_window_and_status_survive_export(mh, tmp_path, event, precision, lo, hi, expected):
    target = row("X", start=lo, end=hi, event=event, precision=precision,
                 date_start_as_printed="ссылка на статью" if event == "OTHER" else lo)
    records, units, world = build(mh, tmp_path, row("BASE", start="1936", end="1937"), target)
    rec, = [r for r in records if r["origin_row"] == "X"]
    assert tuple(rec[k] for k in ("start_min", "start_max", "end_min", "end_max")) == expected
    exact = [e for e in world["events"] if e["time"]["precision"] == "year"]
    assert len(exact) == 1 and exact[0]["time"]["event_date"] == "1936-01-01"
    if event != "OTHER" and (lo or hi):
        t, = mh.timing_records([rec])
        assert (t["kind"], t["y0"], t["y1"]) == ("BOUND", int(lo) if lo else None, int(hi) if hi else None)
    else:
        assert not mh.timing_records([rec])
    ev, = [r for r in mh.read_csv(tmp_path / "evidence.csv") if r["origin_row"] == "X"]
    for key in ("precision", "status", "planned_or_actual", "date_start_iso", "date_end_iso"):
        assert ev[key] == target[key]
    unit, = [u for u in mh.read_csv(tmp_path / "units.csv") if u["evidence_ids"]]
    details = json.loads(unit["calendar_times_json"])
    source, = [r for r in details if r["ev_id"] == rec["ev_id"]]
    for key in ("precision", "status", "planned_or_actual", "date_start_iso", "date_end_iso"):
        assert source[key] == target[key]
    assert json.loads(world["mining_objects"][0]["provenance"]["notes"]) == details


def test_planned_unknown_and_derived_status_remain_in_source_record(mh, tmp_path):
    records, units, world = build(mh, tmp_path, row(), row("P", planned_or_actual="PLANNED"),
                                  row("U", planned_or_actual="UNKNOWN"), row("D", status="DERIVATION"))
    for candidate in records[1:]:
        assert not mh.timing_records([candidate])
    assert len(world["events"]) == 1
    details = json.loads(world["mining_objects"][0]["provenance"]["notes"])
    assert [(t["status"], t["planned_or_actual"]) for t in details] == [
        ("FACT", "ACTUAL"), ("FACT", "PLANNED"), ("FACT", "UNKNOWN"), ("DERIVATION", "ACTUAL")]


def test_coarse_fill_and_alias_do_not_leak_into_geopackage(mh, tmp_path):
    from contextlib import closing
    import sqlite3
    _, units, _ = build(mh, tmp_path, row(), row("P", "северная часть 877 блока", precision="DECADE"),
                        row("F", start="1960", end="1963", event="BACKFILL_START", precision="PART_OF_DECADE"))
    feats = [{**u, "geom": mh._multi(g)} for u, g in units if g is not None]
    gp = tmp_path / "local.gpkg"
    mh.write_gpkg(gp, {"mining_units": ("MULTIPOLYGON", feats, mh.UNIT_COLS)}, "2026-01-01T00:00:00Z", {})
    with closing(sqlite3.connect(gp)) as db:
        item, = db.execute("SELECT extent_scope,calendar_times_json FROM mining_units")
        assert item[0] == "OBJECT_REFERENCE"
        t, = [r for r in json.loads(item[1]) if r["ev_id"] == "C4CAL:F"]
        assert t["precision"] == "PART_OF_DECADE"
        assert (t["date_start_iso"], t["date_end_iso"]) == ("1960", "1963")
