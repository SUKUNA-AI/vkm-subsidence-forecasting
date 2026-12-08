import pytest

from scripts.amhf_p12 import hp_extra_archive as archive, native_bank as bank


@pytest.mark.parametrize("protected", ["B08", "B20", "B23"])
def test_extra_archive_rejects_protected_family_before_reading_any_manifest(protected):
    with pytest.raises(ValueError, match="protected control"):
        archive.load_extra_archive_interval(None, protected)


def test_legacy_named_factor_binding_requires_contiguous_accepted_full_steps(tmp_path):
    calendar = tmp_path / "calendar"
    calendar.mkdir()
    for label in ("FULL", "HALF"):
        path = calendar / f"B10_{label}_STEP_FACTORS"
        path.mkdir()
        for name in archive._FACTOR_FILES:
            (path / name).write_bytes(f"{label}:{name}".encode())
    slots = [dict(parent_clock_s=2, clock_s=8, status="PASS"),
             dict(parent_clock_s=8, clock_s=14, status="PASS")]
    factor_sets = archive._archived_factors(calendar, "B10", slots, 2, 14)
    assert set(factor_sets) == {"3", "6"}
    for step, label in (("3", "HALF"), ("6", "FULL")):
        for name, binding in factor_sets[step].items():
            assert bank.checked(binding).read_bytes() == f"{label}:{name}".encode()
    unequal = [slots[0], dict(parent_clock_s=8, clock_s=16, status="PASS")]
    with pytest.raises(ValueError, match="unique admitted full timestep"):
        archive._archived_factors(calendar, "B10", unequal, 2, 16)
    broken = [slots[0], dict(parent_clock_s=9, clock_s=15, status="PASS")]
    with pytest.raises(ValueError, match="unbroken accepted interval"):
        archive._archived_factors(calendar, "B10", broken, 2, 15)
    held = [slots[0], dict(parent_clock_s=8, clock_s=14, status="HOLD")]
    with pytest.raises(ValueError, match="unbroken accepted interval"):
        archive._archived_factors(calendar, "B10", held, 2, 14)
