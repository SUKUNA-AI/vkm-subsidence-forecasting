"""Independent numeric references for the two small line examples."""

import csv

import pytest

from amhf.__main__ import main


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_survey_metrics(tmp_path):
    line = tmp_path / "line"
    main(["survey", "--input", "examples/line.csv", "--out", str(line), "--horizon", "3", "6"])
    check = tmp_path / "check"
    main(["score", "--forecast", str(line / "forecast.csv"), "--out", str(check),
          "--observed", "examples/observed.csv"])
    rows = read(check / "metrics.csv")
    assert len(rows) == 4
    rmse = {(float(r["years"]), r["method"]): float(r["rmse_mm"]) for r in rows}
    assert rmse == pytest.approx({(3, "forecast"): 1.414840, (6, "forecast"): 2.603832,
                                  (3, "rate"): 2.129279, (6, "rate"): 5.593493}, abs=1e-6)


def test_complete_site_example(tmp_path):
    from hashlib import sha256
    fit = tmp_path / "fit"
    site = "examples/site.json"
    main(["fit", "--site", site, "--development", "examples/fit.json", "--out", str(fit)])
    model = fit / "checkpoint.pt"
    result = tmp_path / "forecast"
    main(["forecast", "--site", site, "--survey", "examples/site-line.csv", "--horizon", "3", "6",
          "--checkpoint", str(model), "--checkpoint-sha256", sha256(model.read_bytes()).hexdigest(),
          "--out", str(result)])
    data = read(result / "forecast.csv")
    assert len(data) == 10
    assert data[0]["marker"] == "D01" and float(data[0]["years"]) == 3
    assert float(data[0]["forecast_mm"]) == pytest.approx(9.297322, abs=1e-5)
    check = tmp_path / "check"
    main(["score", "--forecast", str(result / "forecast.csv"), "--out", str(check),
          "--observed", "examples/site-observed.csv"])
    assert len(read(check / "metrics.csv")) == 8
    for r in read(check / "errors.csv"):
        assert float(r["forecast_error_mm"]) == pytest.approx(float(r["forecast_mm"]) - float(r["observed_mm"]))
    plots = tmp_path / "plots"
    main(["plot", "--input", str(check / "errors.csv"), "--out", str(plots)])
    assert len(list(plots.glob("*.svg"))) == 10
