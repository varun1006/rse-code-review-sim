"""Numerical solver for a series RLC electrical circuit."""

from dataclasses import dataclass
import math
from typing import Dict, Tuple
import numpy as np


@dataclass(frozen=True)
class SourceConfig:
    """Voltage source specification."""

    waveform_type: str
    amplitude_volt: float
    frequency_hz: float = 0.0

    def evaluate(self, t: float) -> float:
        """Evaluate source voltage V(t) at time t in seconds."""
        if self.waveform_type == "dc_step":
            return self.amplitude_volt if t >= 0.0 else 0.0
        if self.waveform_type == "sinusoidal":
            return self.amplitude_volt * math.sin(2.0 * math.pi * self.frequency_hz * t)
        if self.waveform_type == "square":
            if self.frequency_hz <= 0.0:
                raise ValueError("Square wave frequency must be positive.")
            phase = (self.frequency_hz * t) % 1.0
            return self.amplitude_volt if phase < 0.5 else -self.amplitude_volt
        raise ValueError(f"Unsupported waveform type: {self.waveform_type}")


@dataclass(frozen=True)
class CircuitParameters:
    """Physical parameters for a series RLC circuit."""

    resistance_ohm: float
    inductance_henry: float
    capacitance_farad: float

    def __post_init__(self) -> None:
        if self.resistance_ohm < 0.0:
            raise ValueError("Resistance must be non-negative.")
        if self.inductance_henry <= 0.0:
            raise ValueError("Inductance must be strictly positive.")
        if self.capacitance_farad <= 0.0:
            raise ValueError("Capacitance must be strictly positive.")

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


def simulate_rlc(
    params: CircuitParameters,
    source: SourceConfig,
    duration_sec: float,
    time_step_sec: float,
    initial_current_amp: float = 0.0,
    initial_capacitor_voltage_volt: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Integrate the series RLC state equations using 4th-order Runge-Kutta."""
    if duration_sec <= 0.0 or time_step_sec <= 0.0:
        raise ValueError("Duration and time step must be strictly positive.")
    if time_step_sec >= duration_sec:
        raise ValueError("Time step must be smaller than simulation duration.")

    num_steps = int(math.floor(duration_sec / time_step_sec)) + 1
    time = np.linspace(0.0, (num_steps - 1) * time_step_sec, num_steps)

    v_cap = np.zeros(num_steps, dtype=float)
    current = np.zeros(num_steps, dtype=float)
    v_source = np.zeros(num_steps, dtype=float)

    v_cap[0] = initial_capacitor_voltage_volt
    current[0] = initial_current_amp
    v_source[0] = source.evaluate(0.0)

    r = params.resistance_ohm
    l = params.inductance_henry
    c = params.capacitance_farad

    def derivatives(t_val: float, state: Tuple[float, float]) -> Tuple[float, float]:
        vc_val, i_val = state
        dvc_dt = i_val / c
        di_dt = (source.evaluate(t_val) - r * i_val - vc_val) / l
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

    v_res = r * current
    v_ind = v_source - v_res - v_cap

    return {
        "time_sec": time,
        "source_voltage_v": v_source,
        "current_a": current,
        "resistor_voltage_v": v_res,
        "inductor_voltage_v": v_ind,
        "capacitor_voltage_v": v_cap,
    }
