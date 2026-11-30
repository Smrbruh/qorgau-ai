# P5.4 cybersecurity and reliability

Validation host was Windows, Python 3.11.9, Intel N100 and local Edge. Assessment
was limited to the QORGAU working tree and localhost. OWASP ASVS and API Security
Top 10 informed the HTTP review. STRIDE and MITRE ATLAS informed the
[threat model](../docs/threat-model.md). No compliance certification is claimed.

## Results

- The HTTP boundary now checks Host and unsafe-request origin, limits mutation
  bodies and login attempts, and sets CSP, anti-framing, no-sniff and no-store
  headers. Cookie logout requires CSRF and both cookie and bearer tokens revoke
  correctly. Passwords use salted 600,000-iteration PBKDF2-SHA256 with login
  migration. Loopback remains the default and Secure cookies are explicit.
- Event review and its audit entry are one SQLite transaction. Audit records
  are SHA-256 chained from migration. The offline CLI verifies the chain and
  supports independently managed Ed25519 checkpoints. Evidence reads verify
  size and SHA-256. Retention bounds remain 30 days, 64 MiB and 10,000 files.
- The admin Security Center displays actual audit verification, evidence sample
  counts/failures, model checksum, config baseline and the security log. A
  missing configuration baseline is visibly unanchored. Model pinning is
  enforced when constructing the detector. The HUD renders source kinds and
  marks demonstration zones without exposing filesystem paths.
- Local role tests checked unauthenticated, viewer, operator and admin boundaries.
  Evidence lookup is scoped to the requested event. SQL review confirmed bound
  parameters and allowlisted query structure. The React log renders text and
  served assets are preloaded from the trusted build. Request path data does not
  reach the filesystem through asset handling. These are defensive checks,
  without custom exploit payloads or external target testing.

## Reproduction and delivery

Edge 158 loaded the Security Center without page or CSP errors. An operator's
direct API request returned 403. An administrator saw six verified audit entries,
the model checksum result and the startup recovery entry. The authorized
Gothenburg clip processed **360 frames in 34.969 seconds** while 125 status polls
succeeded. A second live session was interrupted by forcing the service process
to exit. Restart marked it failed, retained its record and appended a verified
recovery audit entry. The local run used the available validation host alongside
other checks and is a bounded reliability observation.

```powershell
cd frontend
npm ci
npm run build
cd ..
python -m pytest -o addopts='' -q
python scripts/validate_p54_browser.py --video data/raw/gothenburg.ogv --output artifacts/p5_4 --frames 360
python -m qorgau doctor
```

Targeted regressions verified rollback, event/evidence access, checksum failure,
local symlink rejection, token expiry/revocation, audit migration, signature
verification, asset ranges, SQLite consistency and restore into an isolated
application. Existing tests cover malformed media, retention and restart.
A scratch configuration baseline verified and a modified expected hash returned
a mismatch. See [SECURITY.md](../SECURITY.md) for backup and checkpoint commands.
The final full suite passed **272 tests**, including the local real-model
tests, with one Starlette/AnyIO deprecation warning. Ruff lint and formatting,
the frontend production build, and `qorgau doctor` passed.

## Supply-chain inventory

- [CycloneDX SBOM](p5_4-sbom.cdx.json) lists 152 packages across the validation
  Python environment and the frontend lockfile, including optional platforms.
- [Advisory inventory](p5_4-dependency-advisories.json) contains exact-version PyPI
  lookups and the npm registry audit. npm moved from two flagged packages to zero
  after the Vite update. PyPI returned results for all 32 checked distributions
  and flagged Starlette and three tooling distributions. Open items and mitigated
  call paths are documented in the [findings register](p5_4-findings.md).
- [Secret scan](p5_4-secret-scan.json) covers 196 tracked text files using four
  high-confidence patterns. Its seven matches were illustrative RTSP URLs or
  fixtures. Git history, ignored files, binaries, arbitrary credential formats
  and the native FFmpeg/ONNX dependency advisory inventory are outside scope.
  The snapshot has no separate CycloneDX schema validation.

## Safe Git integration

Review P5.4 against P5.3 commit `56fd99d`. Validate links, security inventory and
the local run before opening or approving an integration PR. Before deployment,
stop the service and preserve a consistent P5.3 database and managed evidence
snapshot. Test the P5.4 SQLite migration against a copy. Record an independently
held checkpoint after acceptance. If rollback is required, recover the matched
P5.3 binaries and pre-migration database/evidence together because older app
connections do not register the new audit SQL function. Keep the migrated copy
for review. The feature branch is published for review without an automatic merge.

Pilot use still requires an approved access and retention policy, authorized
annotated footage and sustained hardware testing. This bounded local run does
not measure field accuracy or long-duration resilience.
