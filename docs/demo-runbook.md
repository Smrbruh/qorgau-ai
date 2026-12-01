# Offline competition demonstration

[Repository overview](../README.md) · [Application gallery](showcase.md) · [Validation record](competition-validation.md)

Use the local Control Center to demonstrate an authorized recording and a separate synthetic event. An x64 host with Python 3.11 is sufficient. The checked-in frontend build requires no Node.js at run time.

## Provisioning and startup

From the repository root on Windows, provision while connected.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[api]'
& $py scripts/download_models.py --model yolox_nano
& $py -m qorgau doctor
Remove-Item Env:QORGAU_CONFIG_PATH -ErrorAction SilentlyContinue
$env:QORGAU_PROFILE = 'legacy'
& $py -m qorgau serve --host 127.0.0.1 --port 8080
```

Open [the loopback Control Center](http://127.0.0.1:8080). A fresh database creates the `admin` account. Read its generated password once from the private startup terminal and change it after signing in. Keep the terminal and runtime artifacts out of public captures. After model, media and dependency provisioning, disconnect the network and repeat startup and playback. [Control Center installation and Unix wrapper](control-center.md#1-start)

The direct Python commands skip PowerShell script execution. To use the repository's unsigned convenience wrapper, set the bypass for that child process only.

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_control_center.ps1
```

## Optional Performance profile

The public download step provisions **Legacy**. The Performance, Balanced and Precision exports are separately provisioned artifacts with exact sizes and SHA-256 pins. Obtain only owner-authorized files for the chosen profile. No learned weights are provided through a public download. Leave any historical `QORGAU_CONFIG_PATH` unset for the V2.4 show run. [Model paths, hashes and contracts](../models/README.md#v24-learned-profiles)

```powershell
Remove-Item Env:QORGAU_CONFIG_PATH -ErrorAction SilentlyContinue
$env:QORGAU_PROFILE = 'performance'
.\.venv\Scripts\python.exe -m qorgau serve --host 127.0.0.1 --port 8080
```

To roll back, stop the server, set `$env:QORGAU_PROFILE = 'legacy'` and launch it again. Restarting loads a fresh pipeline. B4 remains the default event engine for either detector.

## Browser workflow

1. Sign in and open **Video sources**. Add a permitted local recording by absolute path. Use the pinned parking-lot fixture for a public demonstration and follow its attribution. [Fixture acquisition and checksum](control-center.md#reproduce-the-p5-demos-and-benchmark)
2. Open **Zone editor**, draw a polygon, and select **New zone** to stage it. Select **Save all zones** to persist it. Reopen the editor and confirm the saved polygon.
3. Open **Live monitoring**, select the source and **Real video**, then start a new processing session. Sessions load the saved zone configuration at startup. Use the preview, tracks and telemetry to show normal operation. Potential-event output depends on motion, observed dwell, context and policy.
4. After the recorded-video session, select **Synthetic replay** and start a new session with a 300-frame limit. This is the explicitly labeled positive control for event creation. It generates observations locally and keeps the real-video accuracy question separate.
5. In **Events & review**, inspect the synthetic item, gate explanations, observed duration and evidence revisions. Record a review decision and reason. The decision tests the interface and audit workflow.
6. In **Security Center**, use an administrator session to verify model checksum, evidence and audit chain. Check whether a configuration baseline is present. Record only the check outcome. [Integrity, baseline and offline checkpoint commands](../SECURITY.md#integrity-and-recovery-commands)

The completed manual Full HD session returned zero potential events. Use the synthetic control to show the review flow. [Manual results](competition-validation.md#manual-full-hd-recording)

## Reproduce the browser smoke test

Install the existing test extras once and run the validator under Edge against the approved parking-lot fixture. Choose a fresh output directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[api,dev,browser]'
& $py scripts/validate_p5_browser.py --video artifacts/p5/parking.webm --mode synthetic --frames 300 --output artifacts/competition-demo
```

Keep the output, SQLite database, video, logs and evidence outside version control. Retain working data and backups separately. An isolated run can be started with a fresh `--db` and `--runs`. [CLI options and operations](control-center.md) · [Backup and restore](../SECURITY.md)
