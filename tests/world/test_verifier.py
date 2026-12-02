"""Fast tests of scripts/verify_canonical_repository.py (report structure, planted failures, git-object closures).

Planted host paths are assembled at run time so that this file itself carries none.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "verify_canonical_repository.py"
REGISTRY = ROOT / "scripts" / "frozen_references.json"
STATUSES = {"PASS", "FAIL", "WARN", "SKIPPED", "SKIPPED_REF_UNAVAILABLE"}


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_canonical_repository", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module            # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


V = _load_verifier()


def _tree(root: Path, files: dict[str, str | bytes]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
    return root


def _checks(report: dict) -> dict[str, dict]:
    return {c["id"]: c for c in report["checks"]}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Variables that redirect git to another repository. Exported by a caller (e.g. to run tests from WSL against a
# Windows worktree), they override `-C` and made `git init` below write core.worktree into the shared config of the
# real repository and commit into its branch (28.09.2026, twice) — the synthetic repo must never see them.
_GIT_REDIRECT_VARS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR",
                      "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_CONFIG", "GIT_CONFIG_GLOBAL")


def _git(root: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_REDIRECT_VARS
           and not k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")) and k != "GIT_CONFIG_COUNT"}
    done = subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.org",
                           "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", "-c", "core.eol=lf", *args],
                          capture_output=True, text=True, encoding="utf-8", check=True, env=env)
    return done.stdout.strip()


def _has_ref(ref: str) -> bool:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                          capture_output=True).returncode == 0


# ---------------------------------------------------------------- report structure / never raises
def test_report_structure_is_json_and_complete(tmp_path):
    root = _tree(tmp_path, {"README.md": "[ok](docs/a.md) [dir](docs) [web](https://example.org/x) [top](#t)\n",
                            "docs/a.md": "# a\n", "cfg.yaml": "input: data/x.csv\n"})
    report = V.verify(root, groups=["markdown_links", "host_paths"], use_env=False)
    json.loads(json.dumps(report))
    assert list(report)[0] == "status"
    assert report["status"] == "PASS" and report["exit_code"] == 0 and report["blocking_failures"] == []
    assert report["historical_reproduction"]["status"] == "NOT_REQUESTED"
    assert report["historical_reproduction"]["executed_checks"] == 0
    assert report["guarantees"]["models_executed"] == 0 and report["guarantees"]["evaluator_truth_parsed"] is False
    for check in report["checks"]:
        assert set(check) == {"id", "group", "status", "blocking", "summary", "details"}
        assert check["status"] in STATUSES


@pytest.mark.parametrize("current,history,overall,historical,executed,exit_code", [
    (None, ["SKIPPED_REF_UNAVAILABLE", "WARN"], "NOT_RUN", "NOT_RUN", 0, 0),
    ("PASS", ["SKIPPED_REF_UNAVAILABLE", "WARN"], "PASS_WITH_NOT_RUN", "NOT_RUN", 0, 0),
    ("PASS", ["PASS", "SKIPPED_REF_UNAVAILABLE"], "PASS_WITH_NOT_RUN", "PARTIAL", 1, 0),
    ("FAIL", ["SKIPPED_REF_UNAVAILABLE", "WARN"], "FAIL", "NOT_RUN", 0, 1),
    ("PASS", ["FAIL"], "FAIL", "FAIL", 1, 1),
])
def test_missing_history_never_masks_unexecuted_or_failed_checks(
        tmp_path, monkeypatch, current, history, overall, historical, executed, exit_code):
    monkeypatch.setitem(V.CHECKS, "frozen_references", lambda ctx: [
        V.Check(f"frozen:test:{i}", "frozen_references", status, status == "FAIL", "synthetic historical check")
        for i, status in enumerate(history)])
    monkeypatch.setitem(V.CHECKS, "markdown_links", lambda ctx: [
        V.Check("markdown:test", "markdown_links", current, True, "synthetic mandatory current check")])
    groups = ["frozen_references"] + (["markdown_links"] if current else [])
    report = V.verify(tmp_path, groups=groups, use_env=False)
    assert report["status"] == overall and report["exit_code"] == exit_code
    summary = report["historical_reproduction"]
    assert summary["status"] == historical and summary["executed_checks"] == executed
    assert summary["checks"] == len(history)
    if current == "FAIL":
        assert "markdown:test" in report["blocking_failures"]


def test_api_default_does_not_request_historical_reproduction(tmp_path, monkeypatch):
    for group in V.CURRENT_GROUPS:
        monkeypatch.setitem(V.CHECKS, group, lambda ctx, g=group: [
            V.Check(f"{g}:test", g, "PASS", True, "synthetic current check")])
    for group in V.HISTORY_GROUPS:
        monkeypatch.setitem(V.CHECKS, group, lambda ctx: pytest.fail("history was not requested"))
    report = V.verify(tmp_path, use_env=False)
    assert report["status"] == "PASS" and report["exit_code"] == 0
    assert report["historical_reproduction"]["status"] == "NOT_REQUESTED"
    assert report["summary"]["groups_run"] == list(V.CURRENT_GROUPS)


def test_never_raises_on_missing_root_or_broken_registry(tmp_path):
    report = V.verify(tmp_path / "nope", registry_path=tmp_path / "missing.json", use_env=False)
    json.dumps(report)
    assert report["status"] == "FAIL" and report["exit_code"] == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    report = V.verify(tmp_path, registry_path=bad, groups=["registry", "frozen_references", "retired_references"],
                      use_env=False)
    checks = _checks(report)
    assert checks["registry:load"]["status"] == "FAIL" and report["exit_code"] == 1
    bad.write_text(json.dumps({"references": [{"id": "X", "path": "a.json", "sha256": "abc"}]}), encoding="utf-8")
    report = V.verify(tmp_path, registry_path=bad, groups=["registry", "frozen_references", "retired_references"],
                      use_env=False)
    checks = _checks(report)
    assert checks["registry:schema"]["status"] == "FAIL"
    assert checks["frozen_references:registry"]["status"] == "SKIPPED"
    assert not any(c["id"].endswith(":error") for c in report["checks"])


def test_cli_writes_report_and_returns_exit_code(tmp_path, capsys):
    root = _tree(tmp_path, {"README.md": "[gone](missing.md)\n"})
    code = V.main(["--root", str(root), "--only", "markdown_links", "--output"])
    stdout = json.loads(capsys.readouterr().out)
    written = json.loads((root / V.DEFAULT_OUTPUT).read_text(encoding="utf-8"))
    assert code == 1 and stdout["status"] == written["status"] == "FAIL"


def test_cli_stdout_is_lossless_utf8_with_cp1251_stdio(tmp_path):
    missing = "missing-\u2265-\u6e2c.md"
    root = _tree(tmp_path, {"README.md": f"[missing]({missing})\n"})
    output = tmp_path / "report.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("VKM_")}
    env.update(PYTHONIOENCODING="cp1251", PYTHONUTF8="0", PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-B", str(SCRIPT), "--root", str(root),
                           "--only", "markdown_links", "--output", str(output)],
                          capture_output=True, env=env)
    assert done.returncode == 1  # the planted broken link remains a real failure
    assert b"UnicodeEncodeError" not in done.stderr
    stdout = json.loads(done.stdout.decode("utf-8"))
    written = json.loads(output.read_bytes().decode("utf-8"))
    assert stdout == written and stdout["exit_code"] == 1
    assert _checks(stdout)["markdown:links"]["details"]["broken"]["items"][0]["target"] == missing


# ---------------------------------------------------------------- planted failures
def test_planted_broken_link_fails(tmp_path):
    root = _tree(tmp_path, {
        "README.md": "[gone](docs/missing.md) [ok](README.md#x) `[span](nowhere.md)`\n"
                     "```\n[fenced](nowhere.md)\n```\n[ref]: docs/also_missing.md\n",
    })
    report = V.verify(root, groups=["markdown_links"], use_env=False)
    link = _checks(report)["markdown:links"]
    assert link["status"] == "FAIL" and link["blocking"] and report["exit_code"] == 1
    assert sorted(b["target"] for b in link["details"]["broken"]["items"]) == ["docs/also_missing.md",
                                                                             "docs/missing.md"]


@pytest.mark.parametrize("ignored", [False, True])
def test_standalone_subtree_never_inherits_parent_git_identity_or_empty_inventory(tmp_path, ignored):
    parent = _tree(tmp_path / "parent", {"README.md": "# Parent repo\n", ".gitignore": "work/\n" if ignored else ""})
    _git(parent, "init", "-q")
    assert Path(_git(parent, "rev-parse", "--show-toplevel")).resolve() == parent.resolve()
    _git(parent, "add", "README.md", ".gitignore")
    _git(parent, "commit", "-q", "-m", "synthetic parent")
    parent_head = _git(parent, "rev-parse", "HEAD")
    # A generated synthetic quote; no PRIVATE corpus text is read or vendored.
    quote = " ".join("syntheticword" + chr(ord("a") + n) for n in range(25))
    private_raw = ("source_id,quote\nS-1," + quote + "\n").encode()
    public_raw = b"source_id,summary\nS-1,safe public paraphrase\n"
    resources = _tree(parent / "work/private", {"11_evidence_vnext/canonical/records.csv": private_raw})
    nested = _tree(parent / "work/public", {
        "README.md": "[missing](missing.md)\n" + quote + "\n",
        "scripts/public_catalogue_map.json": json.dumps({"records.csv": "evidence/records.csv"}),
        "evidence/records.csv": public_raw,
        "evidence/leak.csv": "source_id,quote\nS-1,synthetic forbidden column\n",
        "evidence/PUBLIC_CATALOGUE_MANIFEST.json": json.dumps({"files": [{"source": "records.csv",
            "target": "evidence/records.csv", "source_sha256": _sha(private_raw), "target_sha256": _sha(public_raw),
            "status": "OK"}]}),
    })
    # Git itself still sees the ancestor; its scoped inventory is empty when
    # ignored. The verifier must instead scan this root's actual filesystem.
    assert _git(nested, "rev-parse", "HEAD") == parent_head
    if ignored: assert _git(nested, "ls-files", "--cached", "--others", "--exclude-standard") == ""
    report = V.verify(nested, resources_root=resources,
        groups=["markdown_links", "leakage", "catalogue_sync"], use_env=False)
    checks = _checks(report)
    assert checks["markdown:links"]["status"] == "FAIL"
    assert checks["markdown:links"]["details"]["broken"]["items"][0]["target"] == "missing.md"
    assert checks["catalogue_sync:manifest"]["status"] == "PASS"
    assert checks["catalogue_sync:public_vs_private"]["status"] == "PASS"
    assert checks["catalogue_sync:verbatim"]["status"] == "FAIL"
    assert checks["catalogue_sync:verbatim"]["details"]["hits"]["items"] == [
        {"file": "README.md", "where": "document", "words": 25}]
    assert checks["leakage:scan"]["status"] == "FAIL"
    assert any("evidence/leak.csv" in problem
               for problem in checks["leakage:scan"]["details"]["problems"]["items"])
    assert report["status"] == "FAIL" and report["exit_code"] == 1
    assert report["repository"] == {"root_name": "public", "git_work_tree": False, "head": None,
                                   "branch": None, "shallow": None}
    assert _git(parent, "rev-parse", "HEAD") == parent_head


def test_exact_non_ascii_git_root_keeps_its_inventory_and_commit_identity(tmp_path):
    root = _tree(tmp_path / "repository-\u2265-\u6e2c", {
        ".gitignore": "scratch.md\n",
        "README.md": "# Exact repo\n",
        "scratch.md": "[ignored scratch](missing.md)\n",
    })
    _git(root, "init", "-q")
    assert Path(_git(root, "rev-parse", "--show-toplevel")).resolve() == root.resolve()
    _git(root, "add", "README.md", ".gitignore")
    _git(root, "commit", "-q", "-m", "synthetic exact non-ASCII root")
    head = _git(root, "rev-parse", "HEAD")
    report = V.verify(root, groups=["markdown_links"], use_env=False)
    assert report["status"] == "PASS" and report["exit_code"] == 0
    assert report["repository"]["git_work_tree"] is True
    assert report["repository"]["head"] == head
    assert _git(root, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("use_git", [False, True])
def test_local_tool_environment_is_outside_verifier_inventory(tmp_path, use_git):
    root = _tree(tmp_path / "repository", {
        "README.md": "[real broken link](missing.md)\n",
        "tools/agent-harness-venv/package/NOTICE.md": "[third-party broken link](absent.md)\n",
    })
    if use_git:
        _git(root, "init", "-q")
        _git(root, "add", "README.md")
        _git(root, "commit", "-q", "-m", "synthetic inventory")
    report = V.verify(root, groups=["markdown_links"], use_env=False)
    broken = _checks(report)["markdown:links"]["details"]["broken"]["items"]
    assert [item["target"] for item in broken] == ["missing.md"]


def test_links_into_externalized_trees_are_nonblocking(tmp_path):
    root = _tree(tmp_path, {"docs/r.md": "[pdf](../inputs/sources/primary/x.pdf)\n"})
    report = V.verify(root, registry_path=REGISTRY, groups=["markdown_links"], use_env=False)
    checks = _checks(report)
    assert checks["markdown:links"]["status"] == "PASS"
    assert checks["markdown:offloaded_links"]["status"] == "WARN" and report["exit_code"] == 0


def test_planted_absolute_and_windows_paths_fail(tmp_path):
    home = "/" + "home" + "/someone/data.csv"
    drive = "D" + ":" + "\\" + "data\\x.csv"
    venv = "." + "\\" + ".venv" + "\\" + "Scripts" + "\\" + "python.exe run.py"
    root = _tree(tmp_path, {
        "configs/run.yaml": f"input: {home}\n",
        "scripts/run.py": f"P = r'{drive}'\n",
        "scripts/hint.json": json.dumps({"command": venv}) + "\n",
        "scripts/ok.py": "URL = 'https://example.org/home/x'\nP = 'data/x.csv'\n",
        "scripts/pragma.py": f"P = '{home}'  # host-path-ok: documented example\n",
        "tests/test_guard.py": f"BAD = '{home}'\n",
        "docs/reset_2026_09/run_kit/tool.py": f"P = '{home}'\n",
        "docs/note.md": f"{home} is fine in prose\n",
    })
    report = V.verify(root, groups=["host_paths"], use_env=False)
    check = _checks(report)["host_paths:code_config"]
    assert check["status"] == "FAIL" and report["exit_code"] == 1
    hits = {(h["file"], h["kind"]) for h in check["details"]["hits"]["items"]}
    assert hits == {("configs/run.yaml", "posix_host_dir"), ("scripts/run.py", "windows_drive"),
                    ("scripts/hint.json", "windows_venv")}
    assert check["details"]["hits_in_exemptions"] == {"docs/reset_2026_09/run_kit/": 1, "tests/": 1}


# ---------------------------------------------------------------- private register / public catalogue
def test_private_register_and_public_catalogue(tmp_path):
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{_sha(b'C')}\nsize 1\n".encode()
    res = _tree(tmp_path / "res", {"01_primary_sources/a.bin": b"A", "02_dissertations/c.bin": pointer})
    header = "resource_id,canonical_path,sha256,size_bytes,evidence_scope,migration_status\n"
    rows = [f"VKM-SRC-001,01_primary_sources/a.bin,{_sha(b'A')},1,VKM_regional,ADDED_BY_USER_EXACT",
            f"VKM-SRC-002,02_dissertations/c.bin,{_sha(b'C')},1,VKM_regional,ADDED_BY_USER_EXACT",
            f"VKM-SRC-003,08_data_archives/old.zip,{_sha(b'Z')},1,LEGACY_RETIRED,RETIRED_FROM_CURRENT_RESEARCH"]
    _tree(res, {"00_registry/SOURCE_REGISTER.csv": header + "\n".join(rows) + "\n"})
    pub = _tree(tmp_path / "pub", {"evidence/sources/source_catalogue.csv":
                                   f"source_id,title,sha256\nVKM-SRC-001,a,{_sha(b'A')}\nVKM-SRC-002,c,{_sha(b'X')}\n"
                                   f"VKM-SRC-999,z,{_sha(b'A')}\nVKM-SRC-003,old,\n"})
    report = V.verify(pub, resources_root=res, groups=["private_sources"], use_env=False)
    checks = _checks(report)
    assert checks["private:register"]["status"] == "PASS"
    files = checks["private:registered_files"]
    assert files["status"] == "WARN" and files["details"]["verified"] == 1        # WARN: one pointer not materialized
    pointer_entry = files["details"]["lfs_pointers_skipped"]["items"][0]
    assert pointer_entry["status"] == "SKIPPED_LFS_POINTER" and pointer_entry["pointer_oid_matches_register"]
    assert [a["id"] for a in files["details"]["absent_by_register_status"]] == ["VKM-SRC-003"]
    catalogue = checks["private:public_catalogues"]
    assert catalogue["status"] == "FAIL" and report["exit_code"] == 1
    assert sorted(p["id"] for p in catalogue["details"]["problems"]["items"]) == ["VKM-SRC-002", "VKM-SRC-999"]
    # without VKM_RESOURCES_ROOT the group is skipped, not failed
    report = V.verify(pub, groups=["private_sources"], use_env=False)
    assert _checks(report)["private:configured"]["status"] == "SKIPPED" and report["exit_code"] == 0


# ---------------------------------------------------------------- frozen references from git objects
def test_closures_from_git_objects_in_synthetic_repo(tmp_path):
    root = tmp_path / "repo"
    gen, a_csv, payload = b"print('gen')\n", b"x\n1\n", b"payload"
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{_sha(payload)}\nsize {len(payload)}\n"
    good = {"inputs": [{"path": "src/gen.py", "sha256": _sha(gen)}],
            "outputs": [{"path": "a.csv", "sha256": _sha(a_csv), "size_bytes": len(a_csv)},
                        {"path": "big.bin", "sha256": _sha(payload), "size_bytes": len(payload)}]}
    bad = {"outputs": [{"path": "../good/a.csv", "sha256": _sha(b"other")}]}
    inventory = f"relative_path,size_bytes,sha256\ndata/good/a.csv,{len(a_csv)},{_sha(a_csv)}\n"
    files = {"src/gen.py": gen, "data/good/a.csv": a_csv, "data/good/big.bin": pointer,
             "data/good/manifest.json": json.dumps(good), "data/bad/manifest.json": json.dumps(bad),
             "data/inventory.csv": inventory}
    _tree(root, files)
    _git(root, "init", "-q")
    # the synthetic repository must be the one git operates on, never the real one
    assert Path(_git(root, "rev-parse", "--show-toplevel")).resolve() == root.resolve()
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "frozen")
    head = _git(root, "rev-parse", "HEAD")

    def ref(rid, path, closure):
        return {"id": rid, "path": path, "sha256": _sha((root / path).read_bytes()), "commit": head,
                "verify_at": [head, "0" * 40], "closure": closure}

    manifest_rule = {"rule": "json_manifest", "sections": ["inputs", "outputs"], "relative_to_manifest_dir": ["outputs"]}
    registry = {"closure_rules": {"none": "", "json_manifest": "", "csv_inventory": ""},
                "nested_manifest_names": ["manifest.json"], "retired_prefixes": [], "externalized_prefixes": [],
                "anchors": [{"name": "frozen/test", "kind": "tag", "commit": head}],
                "references": [ref("GOOD", "data/good/manifest.json", manifest_rule),
                               ref("BAD", "data/bad/manifest.json", manifest_rule),
                               ref("INV", "data/inventory.csv", {"rule": "csv_inventory", "path_column": "relative_path"})]}
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    # the working tree no longer holds the bytes: verification uses git objects only
    for rel in files:
        (root / rel).unlink()
    report = V.verify(root, registry_path=registry_path, groups=["registry", "frozen_references"], use_env=False)
    checks = _checks(report)
    short = head[:7]
    assert checks["registry:schema"]["status"] == "PASS"
    assert checks[f"frozen:GOOD@{short}"]["status"] == "PASS"
    assert checks[f"frozen:GOOD@{short}"]["details"]["by_method"] == {"git_blob": 2, "lfs_oid": 1}
    assert checks[f"frozen:INV@{short}"]["status"] == "PASS"
    assert checks[f"frozen:BAD@{short}"]["status"] == "FAIL"
    assert checks[f"frozen:BAD@{short}"]["details"]["errors"]["items"][0]["kind"] == "hash_or_size"
    skipped = checks["frozen:GOOD@0000000"]
    assert skipped["status"] == "SKIPPED_REF_UNAVAILABLE" and not skipped["blocking"]
    assert "how_to_fix" in skipped["details"]
    assert checks["frozen:anchor:tag:frozen/test"]["status"] == "SKIPPED_REF_UNAVAILABLE"
    assert report["blocking_failures"] == [f"frozen:BAD@{short}"] and report["exit_code"] == 1


def test_frozen_registry_is_well_formed():
    report = V.verify(ROOT, registry_path=REGISTRY, groups=["registry"], use_env=False)
    assert report["status"] == "PASS", report["checks"]
    pins = {r["id"]: r["sha256"] for r in json.loads(REGISTRY.read_text(encoding="utf-8"))["references"]}
    assert pins["SKRU1_SCENARIO_SIMULATION_V2_1"].startswith("a268cd78")
    assert pins["SKRU1_SCENARIO_REPRESENTATION_V2_1_R1"].startswith("0e5501cb")
    assert pins["GATE_B3_T1_B3_V1"].startswith("127fa194")


@pytest.mark.native_source
def test_frozen_references_verify_against_legacy(tmp_path):
    assert _has_ref("legacy") or _has_ref("origin/legacy"), (
        "Historical source qualification requires locally available legacy/origin/legacy Git objects; "
        "explicit selection must fail without those sources. Offline CPU records this native_source test as NOT_RUN."
    )
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for entry in registry["references"]:
        entry["verify_at"] = ["legacy"]
    registry["anchors"] = [a for a in registry["anchors"] if a["kind"] == "branch"]
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    report = V.verify(ROOT, registry_path=path, groups=["registry", "frozen_references", "retired_references"],
                      use_env=False)
    checks = _checks(report)
    for entry in registry["references"]:
        assert checks[f"frozen:{entry['id']}@legacy"]["status"] == "PASS", checks[f"frozen:{entry['id']}@legacy"]
    assert checks["retired:registry_consistency"]["status"] == "PASS"
    assert report["exit_code"] == 0
