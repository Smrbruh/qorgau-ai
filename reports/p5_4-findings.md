# P5.4 security findings register

Severity describes a plausible QORGAU impact under the documented local
deployment and trust boundaries. These findings came from defensive code
inspection, local contract tests and dependency advisory metadata.

| ID | Severity | Verified evidence | Remediation and verification |
| --- | --- | --- | --- |
| S01 | High | A bearer-authenticated logout deleted only the cookie token. Cookie logout also lacked the CSRF dependency. | Delete the authenticated token, require CSRF for cookie logout, and atomically audit revocation. Tests cover both token forms, expiry and administrator route authorization. MJPEG rechecks authentication during delivery. |
| S02 | Medium | The localhost app accepted arbitrary Host and mutation Origin values. The default launchers also accepted proxy metadata from loopback. | Explicit Host allowlist, same-origin mutation enforcement, no trusted forwarded headers by default, restrictive browser headers and optional Secure cookies. Contract tests verify authority and origin rejection and security headers. |
| S03 | High | The evidence API served changed bytes from a registered path without validating the recorded checksum. Resolution alone accepted links within the storage root. | Verify both length and SHA-256, reject linked paths and Windows reparse points, and atomically bind new evidence hashes to audit rows. Tests cover corruption, event/file association, a local symlink and restore. |
| S04 | Medium | Audit records had no chained integrity metadata. Review state and its audit write committed separately. | Migrate existing rows into a transactional SHA-256 chain and couple review writes with their audit entries. Read-only verification and optional Ed25519 checkpoints cover append, rollback, migration, mutation and deletion cases. |
| S05 | Medium | Login failure tracking was a shared unbounded map updated after expensive verification. Mutation JSON bodies had no application-wide limit. | Reserve attempt slots before hashing, cap peer count and body bytes, bound password inputs, and upgrade legacy hashes on successful login. Tests cover the limits and legacy migration. |
| S06 | Medium | The web media path passed local names directly to OpenCV backend discovery and allowed linked files. Nested protocols had no explicit local restriction. | Local regular-file checks, approved binary container signatures and FFmpeg file-only mode with external MOV references disabled. Existing tests reject malformed media and disallowed source classes. Edge exercised authorized local Ogg footage. This is a boundary fix based on the decoder configuration, without a demonstrated outbound request. |
| S07 | Medium | A shared video HUD used the source identifier, which could contain the full local path. | Render a generic source kind or an explicit synthetic label. Mark demo-policy and example zones in the HUD. |
| S08 | High | npm reported high-severity Vite and moderate esbuild advisories in the pinned development stack. | Updated Vite within major 6 and rebuilt the offline bundle. The same npm advisory check returned zero findings afterward. |
| S09 | High | The installed Starlette version was flagged for Windows StaticFiles UNC handling and quadratic FileResponse range merging. QORGAU mounted StaticFiles and used FileResponse on browser bundle routes. | Serve a size-bounded map of preloaded regular build assets with plain responses, avoiding both code paths. The regression checks ordinary asset delivery and that ranges aren't processed. The remaining Starlette dependency advisories stay in the inventory. [UNC advisory](https://osv.dev/vulnerability/GHSA-wqp7-x3pw-xc5r) · [Range advisory](https://osv.dev/vulnerability/GHSA-7f5h-v6xp-fcq8) |

## Open items

- **Starlette package.** The installed version remains flagged under the current
  FastAPI compatibility range. Other listed advisories involve form decoding,
  Host/URL representation or HTTPEndpoint dispatch. QORGAU uses bounded JSON and
  function routes and validates Host before dispatch. Upgrade the FastAPI and
  Starlette pair as a separately tested dependency change before network exposure.
  Scope assessment is not an assertion that the package is vulnerability-free.
- **Python tooling.** The validation environment also reports pip, setuptools and
  pytest advisories. They are tools rather than service endpoints. Use trusted
  package sources and reviewed patched tool versions for provisioning and CI.
- **Pilot boundaries.** Native codecs and decoded dimensions still require
  OS-level isolation/resource limits for hostile media. The shared workspace has
  no per-object tenant isolation, MFA or verified remote TLS deployment.
- **Integrity trust.** Keep protected external baselines and checkpoints to
  detect history rewritten by a database-level attacker. The current chain
  records database history from migration and does not authenticate the scene.
