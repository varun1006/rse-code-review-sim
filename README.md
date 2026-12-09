# Series RLC Circuit Simulator

Containerized Python application that integrates the transient and AC response of a series RLC electrical circuit using a 4th-order Runge-Kutta (RK4) solver.

## Build and Run with Docker

```bash
# Build the Docker image
docker build -t rlc-simulator .

# Run the simulation and write outputs to ./output
docker run --rm -v "$(pwd)/output:/app/output" rlc-simulator

# Run the unit test suite inside the container
docker run --rm rlc-simulator pytest -v
```

## Input & Outputs
- **Input:** `data/circuit_config.json` (defines $R$, $L$, $C$, voltage source waveform, and simulation step/duration)
- **Outputs:** `output/waveforms.csv` (time-series voltages and current) and `output/circuit_response.png` (two-panel response plot)
