# P5 handoff — field hardening and pilot readiness

P3/P4 delivered a working local control center. P5 must turn it into a pilot-grade
system. Nothing below is implemented.

## 1. Blocking inputs (unchanged from P2)

| ID | Need | Why it blocks |
| --- | --- | --- |
| D-02 | Authorized yellow-line footage | real-world event evaluation |
| D-03 | Measured camera geometry | calibrated mode / metric speeds |
| D-05 | Pilot hardware | throughput and thermal validation |
| D-06 | Legal stop duration policy | thresholds are demo values |
| D-07 | Retention and access policy | evidence lifecycle |

## 2. Engineering priorities

1. **Real-world evaluation**: annotate a held-out sample, freeze matching tolerances,
   report event precision/recall with sample sizes. Until then no accuracy claims.
2. **Calibration UX**: two-point known-distance validation, per-zone calibration
   binding, and a warning when calibration is older than the camera mount date.
3. **Spatial index**: neighbour queries are O(n²); 50+ simultaneous tracks miss the
   engine budget. A uniform grid or k-d tree is the documented fix.
4. **Night robustness**: evaluated detector/lighting options (larger model, tiling,
   IR cameras). Current night detection is weak and quality-flagged.
5. **Retention job**: scheduled deletion of evidence/runs with audit records, plus
   storage quotas and alerts.
6. **Deployment**: reverse proxy with TLS for LAN, service unit/Windows service,
   backups, restore drill, health checks and log rotation.
7. **Frontend**: browser automation (Playwright) for real workflow regression tests;
   accessibility pass; keyboard support in the zone editor; large-clip pagination.
8. **Multi-camera**: one worker per camera with a bounded queue, per-source health,
   and no cross-camera identity.
9. **Evidence**: optional signed manifests and access audit for evidence downloads;
   hash-chain the audit log if the customer requires tamper evidence.
10. **Security review**: external review of the auth/session model; add MFA if the
    deployment leaves loopback.

## 3. Explicit non-goals

Automatic fines, legal verdicts, plate/face recognition, cloud inference, mobile app,
and cross-camera vehicle identity remain out of scope.

## 4. Definition of done for P5

* Authorized footage evaluated with a documented, frozen protocol.
* Calibrated mode validated against measured distances.
* Real-time at the pilot camera's vehicle count on approved hardware.
* Retention, backup and access policies implemented and audited.
* Automated browser test of the core workflows (login, add source, draw zone, start
  real session, review event) passing in CI.
