"""CLI entry point for the series RLC circuit simulator."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.circuit import CircuitParameters, SourceConfig, simulate_rlc


def load_config(config_path: Path) -> Dict[str, Any]:
    """Read and parse simulation configuration from a JSON file."""
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(output_path: Path, results: Dict[str, np.ndarray]) -> None:
    """Write simulated time-series waveforms to a CSV file."""
    headers = [
        "time_sec",
        "source_voltage_v",
        "current_a",
        "resistor_voltage_v",
        "inductor_voltage_v",
        "capacitor_voltage_v",
    ]
    rows = zip(*(results[key] for key in headers))

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in rows:
            writer.writerow([f"{val:.8e}" for val in row])


def write_plot(
    output_path: Path,
    results: Dict[str, np.ndarray],
    params: CircuitParameters,
) -> None:
    """Render voltage and current response plots to a PNG file."""
    time_ms = results["time_sec"] * 1e3

    fig, (ax_volt, ax_curr) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    ax_volt.plot(
        time_ms,
        results["source_voltage_v"],
        label="Source Voltage V(t)",
        linestyle="--",
        color="#4b5563",
    )
    ax_volt.plot(
        time_ms,
        results["capacitor_voltage_v"],
        label="Capacitor Voltage v_C(t)",
        color="#2563eb",
        linewidth=1.8,
    )
    ax_volt.set_ylabel("Voltage [V]")
    ax_volt.set_title(
        f"Series RLC Response (f0 = {params.resonant_frequency_hz:.1f} Hz, "
        f"zeta = {params.damping_ratio:.3f})"
    )
    ax_volt.grid(True, alpha=0.3)
    ax_volt.legend(loc="upper right")

    ax_curr.plot(
        time_ms,
        results["current_a"] * 1e3,
        label="Circuit Current i(t)",
        color="#dc2626",
        linewidth=1.8,
    )
    ax_curr.set_xlabel("Time [ms]")
    ax_curr.set_ylabel("Current [mA]")
    ax_curr.grid(True, alpha=0.3)
    ax_curr.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate a series RLC circuit.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("data/circuit_config.json"),
        help="Path to input JSON configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where output CSV and PNG files will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_cfg = load_config(args.config)

    params = CircuitParameters(
        resistance_ohm=float(raw_cfg["resistance_ohm"]),
        inductance_henry=float(raw_cfg["inductance_henry"]),
        capacitance_farad=float(raw_cfg["capacitance_farad"]),
    )

    src_cfg = raw_cfg["source"]
    source = SourceConfig(
        waveform_type=str(src_cfg["type"]),
        amplitude_volt=float(src_cfg["amplitude_volt"]),
        frequency_hz=float(src_cfg.get("frequency_hz", 0.0)),
    )

    sim_cfg = raw_cfg["simulation"]
    results = simulate_rlc(
        params=params,
        source=source,
        duration_sec=float(sim_cfg["duration_sec"]),
        time_step_sec=float(sim_cfg["time_step_sec"]),
        initial_current_amp=float(sim_cfg.get("initial_current_amp", 0.0)),
        initial_capacitor_voltage_volt=float(
            sim_cfg.get("initial_capacitor_voltage_volt", 0.0)
        ),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "waveforms.csv"
    png_path = args.output_dir / "circuit_response.png"

    write_csv(csv_path, results)
    write_plot(png_path, results, params)
    print(f"Simulation complete. Wrote {csv_path} and {png_path}.")


if __name__ == "__main__":
    main()
