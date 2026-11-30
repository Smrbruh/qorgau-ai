# QORGAU AI system threat model

Updated 2026-12-01 for P5.4. The scope includes the Windows host, offline CLI and
browser control center, local video and explicitly authorized CLI streams,
model and configuration loading, the review database, artifacts and recovery.
The assessment uses ASVS, API Security Top 10, STRIDE and MITRE ATLAS as
references. [OWASP ASVS](https://asvs.owasp.org/) ·
[OWASP API Security Top 10](https://api-security.owasp.org/editions/2023/en/0x11-t10/) ·
[Microsoft STRIDE](https://learn.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats) ·
[MITRE ATLAS](https://atlas.mitre.org/)

## Assets and trust boundaries

| Boundary | Data and authority | Control |
| --- | --- | --- |
| Browser or local automation → HTTP API | Login, session, roles, source configuration, human event reviews, preview and evidence | Default loopback bind, Host allowlist, same-origin mutation checks, cookie CSRF header, route roles, bounded JSON bodies, restrictive response headers. Bearer authentication takes precedence when supplied. |
| API → SQLite and audit log | Users, token hashes, sources, polygons, sessions, events, audit entries and evidence metadata | Parameterized DB statements, SQLite WAL, audit trigger inside the audit insert transaction, review status preserved across engine revisions. |
| Authorized file → native OpenCV/FFmpeg → local vision | Input may be malformed or misleading even when handling is authorized | API accepts local regular media, rejects linked paths and Windows remote drives, uses file-only FFmpeg protocol and disables MOV external references. The same local capture boundary applies at import, preview and playback. |
| Model and configuration → detector/engine | Pinned ONNX weights, model manifest, application and demo policy config | Model SHA-256 on detector construction; optional independently stored baseline for the configuration and manifest. Zones are independently validated operator data. Original B4 remains default. |
| Process → runs storage → review | Evidence metadata, JPEG buffers, tracks, timelines and metrics | Evidence files served by database event association, safe paths and checksum verification. Evidence retention runs at startup, on quota pressure and hourly. Auxiliary run outputs need a separate host storage policy. |
| Operations host → offline recovery/Security administrator | SQLite snapshots and verified evidence, audit checkpoints and separately managed keys | Stop the service for file-consistent backup. Use off-host copies and independent checkpoint/key custody. Restrict the application and private-key directories with OS ACLs. |
| CLI → optional camera or network source | Physical device or explicitly authorized URL | The CLI requires authorization flags for network streams and never discovers cameras. That path is distinct from the API; any permitted network destinations and DNS require pilot policy and egress controls. |

The admin manages and inspects the shared workspace. Operators configure, process
and review. Viewers read approved workspace data. All three roles can read
registered-source information, events and evidence. This installation is a single
trust domain with no per-source or per-tenant ACLs. The service account, OS and
credential-handling console are trusted. Media and browser-supplied fields are
untrusted. Limit host access independently of application RBAC.

## Threats and residual exposure

| Area | Threat and controls | Residual exposure |
| --- | --- | --- |
| Spoofing | Unique salted PBKDF2-SHA256 passwords, random hashed session tokens, login throttling, cookie flags, event-review role checks, runtime weight checks. Local Host filtering rejects untrusted destination authorities before handlers. | MFA and federated identity are absent. Same-host malware or a compromised administrator can act with their authority. Direct TLS termination and pilot proxy configuration are outside local validation. |
| Tampering | Audit links bind ordered rows and a stored head. Evidence downloads compare actual bytes and recorded hash. Reviews append an audit record in the same transaction. Reparse points and symlinks are rejected at checked storage boundaries. | Someone with write access to the full DB can recompute an unkeyed chain. A separately kept signed checkpoint proves only the anchored prefix. File and database checks assume the service's private directories are protected from concurrent hostile local writers. |
| Repudiation | Audit records identify the local account and operation. Export signed Ed25519 checkpoints to independent storage. Open and rejected evidence verification has explicit outcomes. | Legacy audit rows receive their first anchor during migration. A stolen credential can impersonate an account. A signed prefix provides integrity evidence without proving the event occurred or the operator witnessed it. |
| Disclosure | Same-origin controls, HttpOnly and SameSite cookies, HTTPS cookie option, no-store API responses, CSP and HTML-safe React rendering, redacted network labels and generic source-kind video HUD labels. No cloud calls or public camera discovery. | Registered source paths and local system details are visible to authenticated workspace roles through existing API contracts. Recordings and backups can contain sensitive material and require host ACLs, encryption at rest and appropriate retention. |
| Denial of service | Bounded mutation bodies, login peers and failure budgets; one processing job, capped status sampling and evidence read/retention budgets; bounded live queue and reconnects. Startup marks interrupted sessions failed. | Native decoder inputs and resolution can still consume memory or CPU. The audit ledger, user clips and ancillary outputs need host quotas. Sustained pilot load and power-loss recovery are unverified. |
| Elevation | Authentication and roles on management routes, CSRF for cookie mutations, event-scoped evidence lookup, bound SQL parameters and preloaded frontend assets. Requested asset paths never reach the filesystem. There are no runtime package or model downloads. | Service-account or host compromise bypasses app roles. Disable external exposure unless separately approved and restrict filesystem and outbound privileges. |
| ML integrity | ATLAS-style model and inference-data manipulation risks are addressed by weight verification, optional baseline, provenance labels and mandatory human review. | Malicious and difficult scenes may still change detections. No authorized annotated pilot footage exists for a field accuracy claim. |

QORGAU filters to vehicles and has no face recognition, plate OCR or re-identification.
Synthetic replay and demonstration zones are labelled. Evidence and software
outputs are potential observations requiring human review. The system issues no
fines or legal findings.

## Recovery and response

Stop ingestion, preserve the database, WAL and run artifacts, and verify against an
independently held checkpoint before trusting a suspect database. Save a read-only
copy for investigation, recover into a separate directory, check the audit chain and
sample evidence before resuming. Shipping the software and backing up operational
data are separate processes. See the operational procedures in [SECURITY.md](../SECURITY.md).
