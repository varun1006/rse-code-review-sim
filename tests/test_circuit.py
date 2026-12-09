"""Unit and integration tests for the series RLC circuit solver."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.circuit import CircuitParameters, SourceConfig, simulate_rlc
from src.main import main

UNDERDAMPED_PARAMS = CircuitParameters(
    resistance_ohm=20.0,
    inductance_henry=0.05,
    capacitance_farad=0.0001,
)
STEP_VOLT = 5.0
ALPHA = 200.0  # R / (2L) = 20 / 0.1
OMEGA_D = 400.0  # sqrt(1/(LC) - alpha^2) = sqrt(200000 - 40000)


def _exact_underdamped_step(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form analytical response for a zero-initial-state underdamped RLC step."""
    decay = np.exp(-ALPHA * t)
    current = (
        STEP_VOLT / (OMEGA_D * UNDERDAMPED_PARAMS.inductance_henry)
        * decay
        * np.sin(OMEGA_D * t)
    )
    v_cap = STEP_VOLT * (
        1.0 - decay * (np.cos(OMEGA_D * t) + (ALPHA / OMEGA_D) * np.sin(OMEGA_D * t))
    )
    return current, v_cap


def _step_max_error(dt: float) -> float:
    res = simulate_rlc(
        UNDERDAMPED_PARAMS,
        SourceConfig(waveform_type="dc_step", amplitude_volt=STEP_VOLT),
        duration_sec=0.02,
        time_step_sec=dt,
    )
    i_exact, vc_exact = _exact_underdamped_step(res["time_sec"])
    return float(
        max(
            np.max(np.abs(res["current_a"] - i_exact)),
            np.max(np.abs(res["capacitor_voltage_v"] - vc_exact)),
        )
    )


def test_dc_step_reaches_steady_state() -> None:
    """Under a 5 V DC step, capacitor voltage should settle at 5 V and current at 0 A."""
    source = SourceConfig(waveform_type="dc_step", amplitude_volt=STEP_VOLT)
    results = simulate_rlc(
        UNDERDAMPED_PARAMS, source, duration_sec=0.2, time_step_sec=0.0001
    )

    assert results["capacitor_voltage_v"][-1] == pytest.approx(5.0, abs=1e-3)
    assert results["current_a"][-1] == pytest.approx(0.0, abs=1e-3)


def test_matches_closed_form_step_response() -> None:
    """Numerical trajectory should match the analytical underdamped step solution."""
    assert _step_max_error(1e-4) < 1e-6


def test_rk4_converges_at_fourth_order() -> None:
    """Halving the time step should reduce global RK4 truncation error by ~16x."""
    ratio = _step_max_error(1e-3) / _step_max_error(5e-4)
    assert ratio == pytest.approx(16.0, rel=0.25)


def test_unstable_step_size_raises_value_error() -> None:
    """Stiff circuit with an oversized time step must fail the RK4 stability check."""
    stiff_params = CircuitParameters(
        resistance_ohm=1e4, inductance_henry=1e-3, capacitance_farad=1e-4
    )
    source = SourceConfig(waveform_type="dc_step", amplitude_volt=5.0)
    with pytest.raises(ValueError, match="unstable"):
        simulate_rlc(stiff_params, source, duration_sec=0.01, time_step_sec=1e-4)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CircuitParameters(-1.0, 0.05, 1e-4),
        lambda: CircuitParameters(math.nan, 0.05, 1e-4),
        lambda: CircuitParameters(10.0, 0.0, 1e-4),
        lambda: CircuitParameters(10.0, 0.05, -1e-4),
        lambda: SourceConfig("triangle", 5.0, 50.0),
        lambda: SourceConfig("sinusoidal", 5.0, 0.0),
        lambda: SourceConfig("square", 5.0, -10.0),
    ],
)
def test_invalid_or_nonfinite_parameters_rejected(factory) -> None:
    """Invalid physical parameters and source configs should raise ValueError."""
    with pytest.raises(ValueError):
        factory()


def test_cli_end_to_end_generates_outputs(tmp_path: Path) -> None:
    """CLI should generate valid CSV and PNG outputs for a valid JSON config."""
    cfg_path = tmp_path / "config.json"
    out_dir = tmp_path / "out"
    cfg_path.write_text(
        json.dumps(
            {
                "resistance_ohm": 10.0,
                "inductance_henry": 0.05,
                "capacitance_farad": 0.0001,
                "source": {"type": "square", "amplitude_volt": 3.0, "frequency_hz": 50.0},
                "simulation": {"duration_sec": 0.02, "time_step_sec": 0.0001},
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(["--config", str(cfg_path), "--output-dir", str(out_dir)])
    assert exit_code == 0

    csv_file = out_dir / "waveforms.csv"
    png_file = out_dir / "circuit_response.png"
    assert csv_file.exists()
    assert png_file.exists() and png_file.stat().st_size > 0

    with csv_file.open("r", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 202  # 1 header + 201 time steps
