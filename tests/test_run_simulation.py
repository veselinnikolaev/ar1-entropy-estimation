import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import run_simulation
from src.estimator import make_estimator

EXPECTED_COLUMNS = (
    "estimator",
    "design",
    "phi",
    "k",
    "L",
    "n_ret",
    "kind",
    "R",
    "bias",
    "rmse",
    "std",
)


def prepare_results(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(run_simulation, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_simulation, "RESULTS_DIR", results)
    monkeypatch.chdir(tmp_path)
    return results


def write_header(path, columns=EXPECTED_COLUMNS):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(columns) + "\n", encoding="utf-8")


def invoke(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["run_simulation", *args])
    capsys.readouterr()
    status = run_simulation.main()
    captured = capsys.readouterr()
    return status, captured.out


def forbid_simulation(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("simulation must not run in validation mode")

    monkeypatch.setattr(run_simulation, "run_grid", fail)
    monkeypatch.setattr(run_simulation, "write_metadata", fail)


def snapshot(directory):
    if not directory.exists():
        return {}
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def tree_state(directory):
    if not directory.exists():
        return {}
    return {
        str(path.relative_to(directory)): (
            path.is_dir(),
            None if path.is_dir() else path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in sorted(directory.rglob("*"))
    }


@pytest.mark.parametrize(
    ("porcelain", "expected"),
    [(" M src/generator.py\n", True), ("", False)],
)
def test_write_metadata_records_git_commit_and_dirty_state(
    tmp_path, monkeypatch, porcelain, expected
):
    def fake_run(command, **_kwargs):
        stdout = "abc123\n" if "rev-parse" in command else porcelain
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(run_simulation.subprocess, "run", fake_run)
    est = make_estimator("kl", {"k_nn": 4})
    args = SimpleNamespace(k_nn=4, seed=0)

    path = run_simulation.write_metadata(
        tmp_path / "meta.json", args, est, [0.0], [1], {"fixed_n": 10}, 5
    )

    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["git_commit"] == "abc123"
    assert metadata["git_dirty"] is expected
    assert metadata["ignored_runner_options"] == []


def test_write_metadata_prefers_state_captured_before_writing_outputs(
    tmp_path, monkeypatch
):
    def fake_run(command, **_kwargs):
        stdout = "abc123\n" if "rev-parse" in command else " M results/run.csv\n"
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(run_simulation.subprocess, "run", fake_run)
    est = make_estimator("kl", {"k_nn": 4})
    args = SimpleNamespace(k_nn=4, seed=0)

    path = run_simulation.write_metadata(
        tmp_path / "meta.json",
        args,
        est,
        [0.0],
        [1],
        {"fixed_n": 10},
        5,
        working_tree_dirty=False,
    )

    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["git_dirty"] is False


def test_git_helpers_return_none_without_git(monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(run_simulation.subprocess, "run", unavailable)

    assert run_simulation.git_commit() is None
    assert run_simulation.git_dirty() is None


def test_required_columns_match_established_layout():
    assert run_simulation.REQUIRED_RESULT_COLUMNS == EXPECTED_COLUMNS


def test_discover_result_csvs_is_recursive(tmp_path, monkeypatch):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "b.csv")
    write_header(results / "a.csv")
    write_header(results / "nested" / "c.csv")

    assert run_simulation.discover_result_csvs() == [
        results / "a.csv",
        results / "b.csv",
        results / "nested" / "c.csv",
    ]


def test_discover_result_csvs_skips_derived_analysis_tables(tmp_path, monkeypatch):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "full_kl_k4_seed0.csv")
    write_header(results / "full_kl_k4_seed0_bootstrap.csv")
    write_header(results / "full_kl_k4_seed0_diagnostics.csv")
    write_header(results / "nested" / "full_kl_k4_seed1.csv")
    write_header(results / "nested" / "full_kl_k4_seed1_bootstrap.csv")
    write_header(results / "nested" / "full_kl_k4_seed1_diagnostics.csv")

    assert run_simulation.discover_result_csvs() == [
        results / "full_kl_k4_seed0.csv",
        results / "nested" / "full_kl_k4_seed1.csv",
    ]


def test_companion_findings_only_for_unpaired_csv(tmp_path, monkeypatch):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "paired.csv")
    (results / "paired.json").write_text("{}", encoding="utf-8")
    write_header(results / "unpaired.csv")

    findings = run_simulation.check_companions(run_simulation.discover_result_csvs())

    expected = (
        f"{Path('results/unpaired.csv')}: "
        f"missing companion JSON {Path('results/unpaired.json')}"
    )
    assert findings == [expected]


def test_header_check_allows_extra_and_reports_missing(tmp_path, monkeypatch):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "extra.csv", (*EXPECTED_COLUMNS, "extra"))
    write_header(
        results / "missing.csv", tuple(c for c in EXPECTED_COLUMNS if c != "rmse")
    )

    findings = run_simulation.check_csv_headers(run_simulation.discover_result_csvs())

    assert len(findings) == 1
    assert "missing.csv" in findings[0]
    assert "rmse" in findings[0]


def test_malformed_header_finding_does_not_stop_other_files(tmp_path, monkeypatch):
    results = prepare_results(tmp_path, monkeypatch)
    (results / "empty.csv").write_text("", encoding="utf-8")
    write_header(results / "valid.csv")

    findings = run_simulation.check_csv_headers(run_simulation.discover_result_csvs())

    assert len(findings) == 1
    assert "empty.csv" in findings[0]


def test_data_rows_are_not_parsed(tmp_path, monkeypatch):
    results = prepare_results(tmp_path, monkeypatch)
    path = results / "bad_rows.csv"
    path.write_text(
        ",".join(EXPECTED_COLUMNS) + "\n" + "a,b,c,d,e,f,g,h,i,j,k,l,m,n\n",
        encoding="utf-8",
    )

    assert run_simulation.check_csv_headers([Path("results/bad_rows.csv")]) == []


def test_validation_does_not_run_simulation_or_modify_files(
    tmp_path, monkeypatch, capsys
):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "full_kl_k4_seed0.csv")
    (results / "full_kl_k4_seed0.json").write_text("{}", encoding="utf-8")
    forbid_simulation(monkeypatch)
    before = snapshot(results)

    status, output = invoke(monkeypatch, capsys, "--validate-results")

    assert status == 0
    assert snapshot(results) == before
    assert "saved" not in output
    assert "done " not in output


def test_validation_without_results_does_not_create_directory(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(run_simulation, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_simulation, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.chdir(tmp_path)
    forbid_simulation(monkeypatch)

    status, output = invoke(monkeypatch, capsys, "--validate-results")

    assert status != 0
    assert not (tmp_path / "results").exists()
    assert "no CSV files found" in output


def test_all_pass_returns_zero_with_summary(tmp_path, monkeypatch, capsys):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "one.csv")
    (results / "one.json").write_text("{}", encoding="utf-8")
    forbid_simulation(monkeypatch)

    status, output = invoke(monkeypatch, capsys, "--validate-results")

    assert status == 0
    assert "validated 1 CSV file(s)" in output
    assert "no findings" in output


def test_any_finding_returns_nonzero(tmp_path, monkeypatch, capsys):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "unpaired.csv")
    forbid_simulation(monkeypatch)

    status, output = invoke(monkeypatch, capsys, "--validate-results")

    assert status != 0
    assert "unpaired.csv" in output
    assert "finding(s)" in output


def test_empty_results_returns_nonzero_with_finding(tmp_path, monkeypatch, capsys):
    prepare_results(tmp_path, monkeypatch)
    forbid_simulation(monkeypatch)

    status, output = invoke(monkeypatch, capsys, "--validate-results")

    assert status != 0
    assert "validated 0 CSV file(s)" in output
    assert "no CSV files found" in output


def test_combined_flags_match_validation_alone(tmp_path, monkeypatch, capsys):
    results = prepare_results(tmp_path, monkeypatch)
    write_header(results / "one.csv")
    (results / "one.json").write_text("{}", encoding="utf-8")
    forbid_simulation(monkeypatch)
    before = snapshot(results)

    alone = invoke(monkeypatch, capsys, "--validate-results")
    combined = invoke(
        monkeypatch,
        capsys,
        "--validate-results",
        "--quick",
        "--seed",
        "7",
        "--estimator",
        "kl",
        "--k_nn",
        "9",
    )

    assert combined == alone
    assert snapshot(results) == before


def test_cli_exit_status_propagates(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    results = tmp_path / "repo" / "results"
    results.mkdir(parents=True)
    write_header(results / "one.csv")
    (results / "one.json").write_text("{}", encoding="utf-8")
    entry = tmp_path / "cli_entry.py"
    entry.write_text(
        "from pathlib import Path\n"
        "from experiments import run_simulation\n"
        f"run_simulation.REPO_ROOT = Path({str(results.parent)!r})\n"
        f"run_simulation.RESULTS_DIR = Path({str(results)!r})\n"
        "raise SystemExit(run_simulation.main())\n",
        encoding="utf-8",
    )
    command = [sys.executable, str(entry), "--validate-results"]

    passed = subprocess.run(
        command, check=False, cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert passed.returncode == 0, passed.stderr

    write_header(results / "two.csv")
    failed = subprocess.run(
        command, check=False, cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert failed.returncode != 0


def test_validation_cli_uses_repo_root_from_other_cwd(tmp_path):
    repo_root = Path(run_simulation.__file__).resolve().parents[1]
    results = repo_root / "results"
    csv_paths = run_simulation.discover_result_csvs()
    assert csv_paths, "repository results/ must contain committed CSV files"
    before = tree_state(results)
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    command = [sys.executable, "-m", "experiments.run_simulation", "--validate-results"]

    completed = subprocess.run(
        command, check=False, cwd=tmp_path, env=env, capture_output=True, text=True
    )

    assert completed.returncode == 0, completed.stderr
    assert f"validated {len(csv_paths)} CSV file(s)" in completed.stdout
    assert "no findings" in completed.stdout
    assert not (tmp_path / "results").exists()
    assert tree_state(results) == before


def test_readme_documents_validation_command():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
        encoding="utf-8"
    )

    assert "uv run python -m experiments.run_simulation --validate-results" in readme
    for command in (
        "uv run pytest",
        "uv run python -m experiments.run_simulation --quick",
        "uv run python -m experiments.run_simulation --estimator kl --k_nn 4 --seed 0",
        'uv run python -m src.plots --pattern "results/full_kl_k4/seed0/full_kl_k4_seed0.csv"',
    ):
        assert command in readme
