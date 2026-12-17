"""Synthetic bounds in an isolated curated mining stream. No measurement data."""
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def mh():
    path = Path(__file__).resolve().parents[2] / "scripts/build_skru1_mine_history.py"
    spec = importlib.util.spec_from_file_location("curated_history", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def entry(identifier, event, **values):
    row = dict(record_id=identifier, object="TEST:BLK:877", part_of_block="северная часть блока", seam="КрII",
               event=event, start_min="", start_max="", end_min="", end_max="", time_basis="условие",
               method_as_printed="сухая закладка", status="FACT (тип) / UNKNOWN (дата)", source_id="VKM-SRC-999",
               page_id="VKM-SRC-999:p0001", locator="test", notes="")
    row.update(values)
    return dict(schema="vkm.curated_source_record/1", record_type="MINING_HISTORY", source_table="test",
                source_sha256="a" * 64, source_record=row, consumer_origin="TEST", site_norm="SKRU1")


def load(mh, path, candidate):
    p = path / mh.CR.INPUT
    p.parent.mkdir(parents=True, exist_ok=True)
    records = [entry("M", "MINING_PERIOD", start_min="1941", start_max="1941", end_min="1950", end_max="1950",
                     method_as_printed="первичная выемка", status="FACT"), candidate]
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    history, objects = mh.load_curated_context(path)
    assert not objects
    return history


@pytest.mark.parametrize("formula", ["1951 + отставание", "1951+1.5", "1951–1953", "1951 (допущение)", "1951-02-31"])
def test_unresolved_expression_keeps_raw_status_without_fill_event(mh, tmp_path, formula):
    item = entry("F", "BACKFILL_PERIOD", start_min=formula, end_max="UNKNOWN")
    history = load(mh, tmp_path, item)
    assert history[1]["start_min"] is None
    mh.write_csv(tmp_path / "source.csv", history, mh.EV_COLS)
    stored = mh.read_csv(tmp_path / "source.csv")[1]
    timing = json.loads(stored["time_expression_json"])
    assert timing["expressions"] == {"start_min": formula}
    assert timing["status"] == item["source_record"]["status"]
    assert timing["time_status"] == "UNRESOLVED_EXPRESSION"
    assert timing["ev_id"] == history[1]["ev_id"]
    result = mh.build_units(history, {}, [], {})
    (unit, _), = result
    assert not unit["backfill_start_min"] and not unit["_backfill"]
    assert json.loads(unit["calendar_times_json"]) == [timing]
    doc = tmp_path / "world.json"
    assert not mh.build_worldspec(result, doc)["errors"]
    world = json.loads(doc.read_bytes())
    assert [r["event_type"] for r in world["events"]] == ["EXTRACTION_PERIOD"]
    assert json.loads(world["mining_objects"][0]["provenance"]["notes"]) == [timing]


@pytest.mark.parametrize("key", ["start_min", "start_max", "end_min", "end_max"])
def test_all_four_bounds_reject_year_prefix(mh, tmp_path, key):
    r = load(mh, tmp_path, entry("X", "MINING_PERIOD", **{key: "1980 + отставание"}))[1]
    assert r[key] is None
    assert json.loads(r["time_expression_json"])["expressions"] == {key: "1980 + отставание"}


def test_literal_iso_dates_and_an_upper_bound_survive(mh, tmp_path):
    r = load(mh, tmp_path, entry("X", "MINING_PERIOD", start_min="1950", start_max="1951-10",
                                 end_min="1952-03-01", end_max="≤ 1953"))[1]
    assert [r[k] for k in ("start_min", "start_max", "end_min", "end_max")] == [1950, 1951, 1952, 1953]
    assert not r.get("time_expression_json")
    assert [t["kind"] for t in mh.timing_records([r])] == ["BOUND"]
