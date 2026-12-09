# Series RLC Circuit Simulator

Containerized Python application that integrates the time-domain transient and driven AC response of a series RLC electrical circuit using a 4th-order Runge-Kutta (RK4) solver.

## Build and Run with Docker

```bash
# Build the Docker image
docker build -t rlc-simulator .

# Run the simulation and write outputs to ./output with host user permissions
mkdir -p output
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)/output:/app/output" rlc-simulator

# Run the unit test suite inside the container
docker run --rm rlc-simulator pytest -v
```

## Run Locally (Without Docker)

```bash
pip install -r requirements.txt
pytest -v
python -m src.main --config data/circuit_config.json --output-dir output
```

## Input & Outputs
- **Input:** `data/circuit_config.json` (defines $R$, $L$, $C$, source waveform `dc_step`/`sinusoidal`/`square`, and `duration_sec`/`time_step_sec`, where `duration_sec` must be an integer multiple of `time_step_sec` within the RK4 stability limit)
- **Outputs:** `output/waveforms.csv` (time-series voltages and current) and `output/circuit_response.png` (two-panel response plot)
