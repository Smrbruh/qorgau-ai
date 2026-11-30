# QORGAU security and recovery

[Documentation index](docs/README.md) · [Administrative Security Center capture](docs/showcase.md#security-center)

![Loopback access, local storage checks and independently held configuration and audit anchors](docs/assets/diagrams/security.svg)

## Report an issue

Report sensitive findings privately through the repository owner's established
private channel or GitHub's private vulnerability reporting if enabled. Provide
the affected commit, component, impact and redacted evidence. Keep credentials,
video, evidence files, private keys and public exploit details out of GitHub
issues and commits. Coordinate operational incidents with the host operator.

## Deployment boundary

Use the default loopback listener. Restrict the application, artifact, model and
backup directories to the service account and authorized administrators. Approve
and check input media provenance. The browser API does not accept network camera
URLs. TLS and proxy configuration for remote service require separate acceptance
testing. For an approved HTTPS proxy deployment, use an explicit
`--trusted-host` and `--secure-cookies`, keep the backend loopback-only, and have
the proxy preserve the original Host. Do not expose the browser API directly over
unencrypted LAN. Treat the one-time bootstrap terminal output and
`QORGAU_ADMIN_PASSWORD` environment as secrets. Change the initial password and
remove the bootstrap secret from service launch configuration. Rotate accounts
and invalidate sessions if credentials are exposed. Distributed identity and MFA
are outside this deployment model.

## Integrity and recovery commands

These examples assume the repository root and an active virtual environment.
Substitute the deployment's database and evidence paths.

```powershell
python -m qorgau security audit-verify --db artifacts/control_center/control_center.sqlite3
python -m qorgau security config-baseline --output D:/offline-control/config-sha256.json
python -m qorgau serve --config-baseline D:/offline-control/config-sha256.json
```

Create the configuration baseline from a reviewed release, then protect it
independently from the app, model manifest and YAML. Regenerate it intentionally
after reviewing any approved update. Anchored startup and processing requests
require all supplied hashes to match. The model file is checked against the
manifest separately.

Optional offline Ed25519 requires OpenSSL 3. Generate and protect the key under
separate custody, preferably on a separate signing host. The private key must be
outside the database directory. The examples assume an ACL-protected offline
key directory. When OpenSSL is absent from PATH, set `--openssl` to the approved
executable, such as Git for Windows' bundled OpenSSL.

```powershell
openssl genpkey -algorithm ED25519 -out D:/offline-keys/qorgau-private.pem
openssl pkey -in D:/offline-keys/qorgau-private.pem -pubout -out D:/offline-keys/qorgau-public.pem
python -m qorgau security audit-checkpoint --db artifacts/control_center/control_center.sqlite3 --private-key D:/offline-keys/qorgau-private.pem --output D:/offline-checkpoints/checkpoint-001.json
python -m qorgau security audit-verify --db artifacts/control_center/control_center.sqlite3 --public-key D:/offline-keys/qorgau-public.pem --checkpoint D:/offline-checkpoints/checkpoint-001.json
```

Keep the trusted public key and latest checkpoint off the application host.
Later appends retain validity of the checkpoint's prefix. Older checkpoints
permit replay of a matching old prefix. Verification exits nonzero on mismatch.
Do not regenerate chain data or a new checkpoint to clear an unexpected mismatch.
Pre-P5.4 history was sealed from the migration-time database.

Stop the control center before backing up so evidence and the SQLite snapshot
agree. Provide an unused backup destination. The command verifies the audit
ledger and included evidence, then publishes the SQLite snapshot and managed
evidence directory together. A restore is an isolated copy of this bundle.

```powershell
python -m qorgau security backup --db artifacts/control_center/control_center.sqlite3 --runs artifacts/control_center/runs --output D:/approved-backups/qorgau-001
Copy-Item -Recurse D:/approved-backups/qorgau-001 D:/restore-test
python -m qorgau security audit-verify --db D:/restore-test/control_center.sqlite3
python -m qorgau serve --port 8081 --db D:/restore-test/control_center.sqlite3 --runs D:/restore-test/runs
```

Check the restored login, Security Center, event review and a managed evidence
download. Source media, configuration, weights, signing keys, timelines and
metrics have separate backup plans. Keep backups encrypted and access-controlled.
Use an isolated host or keep restored sessions private until revoked. Preserve
the original database, WAL and evidence during incident response.
