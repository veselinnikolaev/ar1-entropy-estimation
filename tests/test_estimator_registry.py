import inspect
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments import run_simulation
from src.estimator import ESTIMATORS, make_estimator, register_estimator
from src.experiment import run_grid


def test_registry_maps_names_to_functions():
    assert "kl" in ESTIMATORS
    for name, func in ESTIMATORS.items():
        assert callable(func), name
        parameters = list(inspect.signature(func).parameters.values())
        assert parameters, name
        assert parameters[0].name == "values", name


def test_make_estimator_passes_declared_parameters():
    est = make_estimator("kl", {"k_nn": 7})
    assert est.params == {"k_nn": 7}


def test_make_estimator_rejects_parameters_the_function_does_not_accept():
    def plain(values):
        return float(np.mean(values))

    previous = ESTIMATORS.get("plain")
    ESTIMATORS["plain"] = plain
    try:
        with pytest.raises(ValueError) as excinfo:
            make_estimator("plain", {"k_nn": 7, "unknown": 1, "other": 2})
        message = str(excinfo.value)
        assert "plain" in message
        assert "unknown" in message
        assert "other" in message

        # The allow-listed runner option is still accepted and dropped.
        assert make_estimator("plain", {"k_nn": 7}).params == {}
    finally:
        if previous is None:
            ESTIMATORS.pop("plain", None)
        else:
            ESTIMATORS["plain"] = previous


def test_make_estimator_passes_everything_to_a_kwargs_function():
    def flexible(values, **params):
        return float(np.mean(values) + params["offset"])

    previous = ESTIMATORS.get("flexible")
    ESTIMATORS["flexible"] = flexible
    try:
        est = make_estimator("flexible", {"offset": 2.0, "anything": 1})
        assert est.params == {"offset": 2.0, "anything": 1}
        assert est.estimate(np.array([1.0, 3.0])) == 4.0
    finally:
        if previous is None:
            ESTIMATORS.pop("flexible", None)
        else:
            ESTIMATORS["flexible"] = previous


def test_metadata_records_only_parameters_passed_to_the_estimator(tmp_path, capsys):
    def plain(values):
        return float(np.mean(values))

    previous = ESTIMATORS.get("plain")
    ESTIMATORS["plain"] = plain
    try:
        est = make_estimator("plain", {"k_nn": 9})
        assert est.params == {}
        assert est.ignored_runner_options == ("k_nn",)
        assert "does not accept runner option" in capsys.readouterr().err
        args = SimpleNamespace(k_nn=9, seed=0)
        path = run_simulation.write_metadata(
            tmp_path / "meta.json", args, est, [0.0], [1], {"fixed_n": 10}, 5
        )
        metadata = json.loads(path.read_text(encoding="utf-8"))
        assert metadata["estimator"] == "plain"
        assert metadata["estimator_params"] == {}
        assert metadata["ignored_runner_options"] == ["k_nn"]
        assert metadata["k_nn"] == 9  # CLI value, not claimed as estimator param
    finally:
        if previous is None:
            ESTIMATORS.pop("plain", None)
        else:
            ESTIMATORS["plain"] = previous


def test_make_estimator_warns_only_when_runner_options_are_ignored(capsys):
    est = make_estimator("kl", {"k_nn": 4})
    assert est.ignored_runner_options == ()
    assert capsys.readouterr().err == ""


def test_dummy_estimator_receives_only_retained_values_and_is_recorded(tmp_path):
    calls = []
    ESTIMATORS.pop("dummy", None)

    @register_estimator("dummy")
    def dummy(values):
        array = np.asarray(values)
        calls.append(array)
        return float(array.size)

    try:
        est = make_estimator("dummy", {"k_nn": 99})
        assert est.params == {}
        summary = run_grid(
            est,
            ["fixed_n"],
            [0.9],
            [5],
            {"fixed_n": 20},
            R=3,
            seed=0,
        )

        assert len(calls) == 6  # three AR(1) and three matched-size iid controls
        assert all(array.ndim == 1 for array in calls)
        assert all(array.shape == (20,) for array in calls)
        assert set(summary["estimator"]) == {"dummy"}

        out = tmp_path / "dummy_results.csv"
        summary.to_csv(out, index=False)
        recorded = pd.read_csv(out)
        assert set(recorded["estimator"]) == {"dummy"}
    finally:
        ESTIMATORS.pop("dummy", None)
