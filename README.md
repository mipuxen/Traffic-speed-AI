# TrafficSpeed AI

Camera-based vehicle speed estimation with calibrated gates, uncertainty and privacy-first local processing. Research and educational project. Not an enforcement or surveillance tool.

## Status

Stage 1A: pure-Python math core (`src/trafficspeed/mathcore`). No camera, AI model, network or UI yet.

## Run the tests

```bash
python -m pytest            # with pytest installed
PYTHONPATH=src python -m unittest discover -s tests -t .   # zero installs
```

Passing synthetic tests do not prove real-world accuracy.

## Core formulas

- Two-gate speed: `v = D / (t2 - t1)` in m/s; km/h = 3.6 × m/s.
- Gate-crossing time: `alpha = q0 / (q0 - q1)`, `t = t0 + alpha (t1 - t0)`.
- Uncertainty (independent errors): `sigma_v = hypot(sigma_D / dt, D sigma_dt / dt^2)`.
