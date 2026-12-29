from pathlib import Path
import subprocess
import sys

import pytest

from amhf.__main__ import main


def test_forecast_does_not_invent_site(capsys, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["forecast", "--survey", "examples/line.csv", "--horizon", "3", "--out", str(tmp_path)])
    assert exc.value.code == 2
    errors = capsys.readouterr().err
    assert "--site" in errors and "--checkpoint" in errors
    assert not list(tmp_path.iterdir())


def test_survey_without_extra_packages(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples"
    script = """
import sys
from amhf.__main__ import main
main(['survey', '--input', sys.argv[1], '--out', sys.argv[2], '--horizon', '3', '6'])
assert not {'torch', 'scipy', 'physicsnemo'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script, str(example / "line.csv"), str(tmp_path)], check=True)
    file = tmp_path / "forecast.csv"
    original = file.read_bytes()
    main(["score", "--forecast", str(file), "--observed", str(example / "observed.csv"),
          "--out", str(tmp_path / "score")])
    assert (tmp_path / "score" / "metrics.csv").is_file()
    assert file.read_bytes() == original


@pytest.mark.parametrize("bad", ['"4"5', '"4'])
def test_invalid_csv_is_rejected_without_traceback(tmp_path, capsys, bad):
    source = tmp_path / "broken.csv"
    source.write_text(f"marker,distance_m,years,forecast_mm\nA,0,3,1\nB,10,3,{bad}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["plot", "--input", str(source), "--out", str(tmp_path / "plots")])
    assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
    assert not (tmp_path / "plots").exists()
