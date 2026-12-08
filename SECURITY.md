# Security policy

TrafficSpeed AI is a local, offline research tool. This page states what it protects against, how, and what remains a risk.

## Reporting a vulnerability

Open a private security advisory on this repository (Security tab, "Report a vulnerability"). Do not include real footage, plates, faces or credentials in the report.

## Threat model

| Threat | Mitigation in the code | Residual risk |
| --- | --- | --- |
| Remote attacker reaching the tool | No server is started by the CLI; no inbound ports | A future dashboard must bind to loopback by default |
| Camera URL pointing at the internet or cloud metadata (SSRF) | `validate_endpoint` allows only private or loopback IPs or hostnames passed with `--allow-host`; blocks metadata addresses and embedded redirect URLs | A trusted hostname could be re-pointed by local DNS |
| Credential leakage | Stream URLs are redacted in all output; `TRAFFICSPEED_STREAM_URL` keeps them off the command line | Credentials remain in the process environment |
| Malicious or corrupt video files | Decoding through PyAV/FFmpeg; timestamps validated; no shell calls | FFmpeg decoder vulnerabilities; keep PyAV updated |
| Compromised model weights | SHA-256 pinned in `scripts/download_weights.py`; models load through ONNX Runtime / OpenCV, never pickle | Hashes were recorded on first download, not published by the vendors |
| Compromised dependency | Permissive, widely used packages only; CI runs synthetic tests with no secrets | No lock file with hashes yet |
| Accidental commit of footage, weights or logs | `.gitignore` excludes video, images, weights, databases, logs and `.env` | Review staged files before every push |
| Frames left on disk | Frames are kept in memory only (bounded queue for live sources); nothing is written | OS swap and crash dumps may still hold memory pages |

## Network behaviour

- Runtime: no outbound traffic except to the camera endpoint you configure. No telemetry, analytics, update checks or cloud APIs.
- Setup: `scripts/download_weights.py` is the only network step and must be run explicitly.
- This has not yet been verified with a blocked-egress integration test; treat it as a design property until then.

## Supported versions

Only the latest commit on `main` receives fixes.
