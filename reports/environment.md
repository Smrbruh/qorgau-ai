# Environment audit — QORGAU AI

Audit performed: **2026-11-30**, on the build machine used for all P1 measurements.
Commands are listed so the audit can be repeated.

## 1. Summary

| Item | Finding |
| --- | --- |
| Operating system | Windows 11, version `10.0.26200.9974` (x64) |
| CPU | **Intel(R) N100** (Alder Lake-N), 4 cores / 4 logical processors, no SMT, ~0.8 GHz idle / burst to ~3.4 GHz |
| RAM | 16,126 MiB (~15.7 GiB) |
| Disk | 475.8 GB total, **7.7 GB free** (low — see §7) |
| GPU | Intel UHD Graphics (integrated only). **No CUDA, no ROCm**: `nvidia-smi`, `rocm-smi`, `clinfo` all absent |
| Python (default) | 3.14.4 |
| Python (project) | **3.11.9**, project virtualenv `.venv` |
| Inference backend | ONNX Runtime 1.20.1, available providers: `AzureExecutionProvider`, `CPUExecutionProvider`; **selected: CPUExecutionProvider** |
| Git | 2.54.0.windows.1 |
| FFmpeg | 8.1.2 `full_build` (gyan.dev) — development/verification tool only, **not a runtime dependency** |
| GitHub CLI | not installed |
| Package index reachable | yes (PyPI via pip) |
| Camera hardware | none attached; USB/RTSP paths cannot be verified here |

## 2. Method

```powershell
cmd /c ver
Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0'
Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
py -0                      # installed Python versions
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip list
.\.venv\Scripts\python.exe -c "import onnxruntime; print(onnxruntime.get_available_providers())"
git --version ; ffmpeg -version
python -c "import shutil; print(shutil.disk_usage('C:/'))"
```

`Get-CimInstance` (WMI) is blocked by the execution sandbox on this host, so CPU
model, OS build and display adapters were read from the registry instead. The
values above are the registry values, not assumptions.

## 3. Python environment

| Package | Version | License |
| --- | --- | --- |
| Python | 3.11.9 | PSF-2.0 |
| numpy | 2.1.3 | BSD-3-Clause |
| opencv-python-headless | 4.10.0.84 | Apache-2.0 |
| onnxruntime | 1.20.1 | MIT |
| PyYAML | 6.0.2 | MIT |
| pytest | 8.3.3 | MIT |
| ruff | 0.7.4 | MIT |

The virtualenv is at `.venv/` (git-ignored). The globally installed Python 3.14 was
**not** used: the project baseline is 3.11.

## 4. Inference providers

`onnxruntime.get_available_providers()` returns:

```
['AzureExecutionProvider', 'CPUExecutionProvider']
```

* `CPUExecutionProvider` is the only provider the detector requests explicitly.
* `AzureExecutionProvider` is never used: it would send inference to a cloud
  service and violate the offline constraint.
* No CUDA/TensorRT/OpenVINO provider is present, and the detector does not attempt
  to load one.

## 5. Hardware reality check

The N100 is a 6 W-class mini-PC/edge CPU, which is *representative of the lower end
of possible pilot hardware* — a useful accident. Consequences:

* CPU-bound inference dominates: 31-40 ms per 416x416 frame, ~70-76 % of one
  machine's total CPU capacity during a run.
* Thermal/clock throttling makes run-to-run variance significant (19.9-25.0 FPS on
  the same clip). Benchmarks are reported with repeats, not a single best run.
* Any future GPU/OpenVINO work must be justified against this baseline.

## 6. Software supply chain

* Dependencies are installed from PyPI into a local venv; no runtime installation
  and no dynamic plugin loading.
* Model weights are fetched once from a pinned URL and verified by SHA-256
  (`models/manifest.json`).
* No credentials are stored in the repository or in the environment of the tool.

## 7. Risks observed in this environment

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Only 7.7 GB free disk | Large clips/datasets may not fit; pip caches can fill the disk | Keep `data/` small; `pip cache purge` if needed; do not commit artifacts |
| Shared/thermal-throttled CPU | Benchmark variance up to ~25 % | Report medians/ranges over repeated runs; record hardware |
| Headless OpenCV wheel | `cv2.imshow` unavailable; live preview untestable | Clear error path; preview is an optional extra (`pip install opencv-python`) |
| No camera/RTSP hardware | Live ingestion code is implemented but unverified | Documented as unverified; test with authorized cameras before pilot |
| WMI/CIM blocked in sandbox | Some OS facts had to come from the registry | Commands recorded above; values cross-checked |
| `git` HTTPS in this sandbox required `http.sslBackend=openssl` (schannel credential error) | Git operations against GitHub | Repository-local config `http.sslBackend=openssl`; no impact on the product |

## 8. Reproducibility notes

* All measurements in `reports/p1-report.md` were produced on this machine with
  `num_threads = 4` unless stated otherwise, ONNX Runtime 1.20.1, 416x416 input.
* Re-running the same benchmark will not reproduce the exact FPS; the report gives
  the observed range and the full JSON artifacts (`artifacts/benchmark_*.json`).
* The validation clip is not committed (CC BY 3.0, see `data/README.md`); the test
  fixture is committed under CC0 and documented in `tests/fixtures/README.md`.
