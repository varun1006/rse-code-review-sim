"""Unit tests for the series RLC circuit solver."""

import numpy as np
import pytest

from src.circuit import CircuitParameters, SourceConfig, simulate_rlc


def test_dc_step_reaches_steady_state() -> None:
    """Under a 5 V DC step, capacitor voltage should settle at 5 V and current at 0 A."""
    params = CircuitParameters(
        resistance_ohm=20.0,
        inductance_henry=0.05,
        capacitance_farad=0.0001,
    )
    source = SourceConfig(waveform_type="dc_step", amplitude_volt=5.0)
    results = simulate_rlc(params, source, duration_sec=0.2, time_step_sec=0.0001)

    assert results["capacitor_voltage_v"][-1] == pytest.approx(5.0, abs=1e-3)
    assert results["current_a"][-1] == pytest.approx(0.0, abs=1e-3)


def test_kirchhoff_voltage_law_holds_at_all_steps() -> None:
    """Sum of element voltages must equal source voltage at every time step."""
    params = CircuitParameters(
        resistance_ohm=10.0,
        inductance_henry=0.05,
        capacitance_farad=0.0001,
    )
    source = SourceConfig(
        waveform_type="sinusoidal", amplitude_volt=5.0, frequency_hz=50.0
    )
    results = simulate_rlc(params, source, duration_sec=0.05, time_step_sec=0.0001)

    total_drop = (
        results["resistor_voltage_v"]
        + results["inductor_voltage_v"]
        + results["capacitor_voltage_v"]
    )
    np.testing.assert_allclose(total_drop, results["source_voltage_v"], atol=1e-12)


def test_invalid_component_values_raise_value_error() -> None:
    """Non-positive inductance or capacitance should be rejected."""
    with pytest.raises(ValueError):
        CircuitParameters(
            resistance_ohm=10.0, inductance_henry=0.0, capacitance_farad=0.0001
        )
    with pytest.raises(ValueError):
        CircuitParameters(
            resistance_ohm=10.0, inductance_henry=0.05, capacitance_farad=-1e-4
        )
