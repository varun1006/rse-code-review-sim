"""Numerical solver for a series RLC electrical circuit."""

from dataclasses import dataclass
import math
from typing import Dict, Tuple
import numpy as np

_VALID_WAVEFORMS = ("dc_step", "sinusoidal", "square")
_MAX_SIMULATION_STEPS = 10_000_000


@dataclass(frozen=True)
class SourceConfig:
    """Voltage source specification."""

    waveform_type: str
    amplitude_volt: float
    frequency_hz: float = 0.0

    def __post_init__(self) -> None:
        if self.waveform_type not in _VALID_WAVEFORMS:
            raise ValueError(
                f"Unsupported waveform type {self.waveform_type!r}; "
                f"expected one of {_VALID_WAVEFORMS}."
            )
        if not math.isfinite(self.amplitude_volt):
            raise ValueError("Source amplitude must be finite.")
        if not math.isfinite(self.frequency_hz):
            raise ValueError("Source frequency must be finite.")
        if self.waveform_type != "dc_step" and self.frequency_hz <= 0.0:
            raise ValueError(
                f"{self.waveform_type} source requires a strictly positive frequency."
            )
        if self.waveform_type == "dc_step" and self.frequency_hz < 0.0:
            raise ValueError("Frequency must be non-negative.")

    def evaluate(self, t: float) -> float:
        """Evaluate source voltage V(t) at time t in seconds."""
        if self.waveform_type == "dc_step":
            return self.amplitude_volt if t >= 0.0 else 0.0
        if self.waveform_type == "sinusoidal":
            return self.amplitude_volt * math.sin(2.0 * math.pi * self.frequency_hz * t)
        phase = (self.frequency_hz * t) % 1.0
        return self.amplitude_volt if phase < 0.5 else -self.amplitude_volt


@dataclass(frozen=True)
class CircuitParameters:
    """Physical parameters for a series RLC circuit."""

    resistance_ohm: float
    inductance_henry: float
    capacitance_farad: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.resistance_ohm) and self.resistance_ohm >= 0.0):
            raise ValueError("Resistance must be finite and non-negative.")
        if not (math.isfinite(self.inductance_henry) and self.inductance_henry > 0.0):
            raise ValueError("Inductance must be finite and strictly positive.")
        if not (math.isfinite(self.capacitance_farad) and self.capacitance_farad > 0.0):
            raise ValueError("Capacitance must be finite and strictly positive.")

    @property
    def resonant_frequency_hz(self) -> float:
        """Undamped natural frequency f0 in Hz."""
        omega_0 = 1.0 / math.sqrt(self.inductance_henry * self.capacitance_farad)
        return omega_0 / (2.0 * math.pi)

    @property
    def damping_ratio(self) -> float:
        """Dimensionless damping ratio zeta."""
        return (self.resistance_ohm / 2.0) * math.sqrt(
            self.capacitance_farad / self.inductance_henry
        )


def _validate_rk4_stability(params: CircuitParameters, dt: float) -> None:
    """Ensure time step dt lies inside the explicit RK4 linear stability region."""
    poles = np.roots(
        [
            1.0,
            params.resistance_ohm / params.inductance_henry,
            1.0 / (params.inductance_henry * params.capacitance_farad),
        ]
    )
    z = dt * poles
    amplification = np.abs(1.0 + z + (z**2) / 2.0 + (z**3) / 6.0 + (z**4) / 24.0)
    if np.any(amplification > 1.0):
        raise ValueError(
            f"time_step_sec={dt:g} is numerically unstable for explicit RK4 "
            f"(max |pole| = {np.max(np.abs(poles)):.3g} 1/s); reduce time_step_sec."
        )


def simulate_rlc(
    params: CircuitParameters,
    source: SourceConfig,
    duration_sec: float,
    time_step_sec: float,
    initial_current_amp: float = 0.0,
    initial_capacitor_voltage_volt: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Integrate the series RLC state equations using 4th-order Runge-Kutta."""
    if not (math.isfinite(duration_sec) and math.isfinite(time_step_sec)):
        raise ValueError("Duration and time step must be finite.")
    if duration_sec <= 0.0 or time_step_sec <= 0.0:
        raise ValueError("Duration and time step must be strictly positive.")
    if time_step_sec >= duration_sec:
        raise ValueError("Time step must be smaller than simulation duration.")
    if not (
        math.isfinite(initial_current_amp)
        and math.isfinite(initial_capacitor_voltage_volt)
    ):
        raise ValueError("Initial conditions must be finite.")

    ratio = duration_sec / time_step_sec
    n_intervals = round(ratio)
    if not math.isclose(ratio, n_intervals, rel_tol=1e-9):
        raise ValueError("duration_sec must be an integer multiple of time_step_sec.")
    if n_intervals > _MAX_SIMULATION_STEPS:
        raise ValueError(
            f"Simulation requires {n_intervals} steps, exceeding limit of {_MAX_SIMULATION_STEPS}."
        )

    _validate_rk4_stability(params, time_step_sec)

    num_steps = n_intervals + 1
    time = np.arange(num_steps, dtype=float) * time_step_sec

    v_cap = np.zeros(num_steps, dtype=float)
    current = np.zeros(num_steps, dtype=float)
    v_source = np.zeros(num_steps, dtype=float)

    v_cap[0] = initial_capacitor_voltage_volt
    current[0] = initial_current_amp
    v_source[0] = source.evaluate(0.0)

    resistance = params.resistance_ohm
    inductance = params.inductance_henry
    capacitance = params.capacitance_farad

    def derivatives(t_val: float, state: Tuple[float, float]) -> Tuple[float, float]:
        vc_val, i_val = state
        dvc_dt = i_val / capacitance
        di_dt = (source.evaluate(t_val) - resistance * i_val - vc_val) / inductance
        return dvc_dt, di_dt

    dt = time_step_sec
    for idx in range(num_steps - 1):
        t_n = time[idx]
        state_n = (v_cap[idx], current[idx])

        k1 = derivatives(t_n, state_n)
        k2 = derivatives(
            t_n + 0.5 * dt,
            (state_n[0] + 0.5 * dt * k1[0], state_n[1] + 0.5 * dt * k1[1]),
        )
        k3 = derivatives(
            t_n + 0.5 * dt,
            (state_n[0] + 0.5 * dt * k2[0], state_n[1] + 0.5 * dt * k2[1]),
        )
        k4 = derivatives(
            t_n + dt,
            (state_n[0] + dt * k3[0], state_n[1] + dt * k3[1]),
        )

        v_cap[idx + 1] = state_n[0] + (dt / 6.0) * (
            k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]
        )
        current[idx + 1] = state_n[1] + (dt / 6.0) * (
            k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]
        )
        v_source[idx + 1] = source.evaluate(time[idx + 1])

    if not (np.all(np.isfinite(v_cap)) and np.all(np.isfinite(current))):
        raise FloatingPointError("Non-finite values encountered during RK4 integration.")

    v_res = resistance * current
    v_ind = v_source - v_res - v_cap

    return {
        "time_sec": time,
        "source_voltage_v": v_source,
        "current_a": current,
        "resistor_voltage_v": v_res,
        "inductor_voltage_v": v_ind,
        "capacitor_voltage_v": v_cap,
    }
