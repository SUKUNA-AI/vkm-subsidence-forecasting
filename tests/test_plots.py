from xml.etree import ElementTree as ET

import pytest

from amhf.plots import plot


def _draw(tmp_path, text):
    source = tmp_path / "input.csv"
    source.write_text(text, encoding="utf-8-sig")
    files = plot(source, tmp_path / "out")
    assert source.read_text(encoding="utf-8-sig") == text
    return {f.name: ET.parse(f).getroot() for f in files}


def test_irregular_profile_no_plan(tmp_path):
    pages = _draw(tmp_path, (
        "marker,distance_m,years,rate_mm,forecast_mm\n"
        "В,100,3,7,9\nА<&>,0,3,-2,-4\nБ,10,3,5,6\n"
    ))
    assert list(pages) == ["profile_3y.svg"]
    profile = pages["profile_3y.svg"]
    curves = profile.findall("{*}polyline")
    assert len(curves) == 2
    xs = [float(p.split(",")[0]) for p in curves[-1].get("points").split()]
    assert (xs[1] - xs[0]) / (xs[2] - xs[0]) == pytest.approx(0.1, abs=1e-5)
    assert "А<&>" in "".join(profile.itertext())


def test_error_plan_keeps_scale_and_sign_across_horizons(tmp_path):
    pages = _draw(tmp_path, (
        "marker,distance_m,years,x_m,y_m,forecast_error_mm\n"
        "A,0,6,400000,6700000,1\nB,90,6,400060,6700060,-8\n"
        "A,0,1.5,400000,6700000,1\nB,90,1.5,400060,6700060,-1\n"
    ))
    assert list(pages) == ["errors_1.5y.svg", "errors_map_1.5y.svg", "errors_6y.svg", "errors_map_6y.svg"]
    plan = pages["errors_map_1.5y.svg"]
    assert plan.find("{*}polyline") is None
    a, b = plan.findall("{*}circle[{*}title]")
    assert float(b.get("cx")) - float(a.get("cx")) == pytest.approx(float(a.get("cy")) - float(b.get("cy")))
    assert a.get("fill") != b.get("fill")
    assert a.get("fill") == pages["errors_map_6y.svg"].find("{*}circle[{*}title]").get("fill")


def test_full_table_constant_values(tmp_path):
    pages = _draw(tmp_path, (
        "marker,distance_m,years,x_m,y_m,rate_mm,mechanical_mm,baseline_mm,common_mm,spatial_mm,"
        "forecast_mm,observed_mm,rate_error_mm,forecast_error_mm\n"
        "A,0,2,0,0,2,1,1,1,0,2,2,0,0\n"
        "B,1,2,1,0,2,1,1,1,0,2,2,0,0\n"
    ))
    assert len(pages["profile_2y.svg"].findall("{*}polyline")) == 5
    assert len(pages["corrections_2y.svg"].findall("{*}polyline")) == 2
    assert len(pages["errors_2y.svg"].findall("{*}polyline")) == 2
    assert len(pages["errors_map_2y.svg"].findall("{*}circle[{*}title]")) == 2
    with pytest.raises(ValueError, match="пустая"):
        plot(tmp_path / "input.csv", tmp_path / "out")


@pytest.mark.parametrize("rows", ["", "A,1,1,nan", "A,1,0,1", "A,1,1,0\nA,2,1,1", "A,1,1,0\nB,1,1,1"])
def test_invalid_input_creates_no_files(tmp_path, rows):
    with pytest.raises(ValueError):
        _draw(tmp_path, "marker,distance_m,years,forecast_mm\n" + rows)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("later", [
    "A,0,6,0,1,1\n",                         # отсутствует B
    "A,0,6,0,1,1\nC,1,6,0,2,2\n",           # подмена B
    "A,0,6,0,1,1\nB,2,6,0,2,2\n",           # другое расстояние
    "A,0,6,1,1,1\nB,1,6,0,2,2\n",           # другой X
    "A,0,6,0,1,1\nB,1,6,0,3,2\n",           # другой Y
])
def test_same_line_required_at_all_horizons(tmp_path, later):
    with pytest.raises(ValueError, match="состав или положение"):
        _draw(tmp_path, "marker,distance_m,years,x_m,y_m,forecast_mm\nA,0,3,0,1,1\nB,1,3,0,2,2\n" + later)
    assert not (tmp_path / "out").exists()


def test_duplicate_pair_but_not_one_coordinate_rejected(tmp_path):
    header = "marker,distance_m,years,x_m,y_m,forecast_mm\nA,0,3,0,1,1\n"
    with pytest.raises(ValueError, match="обе координаты"):
        _draw(tmp_path, header + "B,1,3,0,1,2\n")
    assert not (tmp_path / "out").exists()
    pages = _draw(tmp_path, header + "B,1,3,0,2,2\nC,2,3,1,2,3\n")
    assert len(pages["map_3y.svg"].findall("{*}circle")) == 3


@pytest.mark.parametrize("char", ["\x01", "\ufffe", "\uffff"])
def test_invalid_svg_marker_rejected(tmp_path, char):
    with pytest.raises(ValueError, match="недопустимый символ"):
        _draw(tmp_path, f"marker,distance_m,years,forecast_mm\nA{char},0,3,1\n")
    assert not (tmp_path / "out").exists()


def test_roundoff_does_not_create_visible_slope(tmp_path):
    pages = _draw(tmp_path, "marker,distance_m,years,forecast_mm\nA,0,3,3\nB,1,3,3.0000000000000004\n")
    profile = pages["profile_3y.svg"]
    a, b = profile.findall("{*}circle")
    assert a.get("cy") == b.get("cy")
    ticks = [t.text for t in profile.findall("{*}text") if t.get("text-anchor") == "end"]
    assert len(set(ticks)) == len(ticks) >= 3
