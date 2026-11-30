# P5.3 professional UI

QORGAU now uses a compact operations shell, a flat dark palette, an original SVG
mark and favicon, and system fonts with tabular numerals. The layout brings
video, session actions and telemetry together. The review queue and decision
controls sit beside the event timeline, required gates and evidence revisions.
The source table filters by name, identifier or path. The polygon editor can
draw, drag or enter vertex coordinates and edit saved polygons.

Real footage and synthetic replay are labelled in the controls, preview and
event surfaces. The engine panel identifies B4 as the production default and
the experimental engine as a separate CLI opt-in. KK, RU and EN cover the
operator controls and standard statuses. Stored names and engine diagnostic
records retain their original text.

Reference principles were video-first monitoring, explicit playback time,
tabular telemetry and decision context. The layout and artwork are built for
QORGAU. [Genetec monitoring](https://techdocs.genetec.com/r/en-US/Security-Center-User-Guide-5.13/Overview-of-the-Monitoring-task) · [Milestone timeline](https://doc.milestonesys.com/xprotect/xprotect-smart-client/2026r2/en/the-main-timeline) · [Grafana tables](https://grafana.com/docs/grafana/latest/visualizations/panels-visualizations/visualizations/table/) · [Palantir Gotham](https://www.palantir.com/platforms/gotham/)

## Windows Edge verification

At **1920×1080** and **1366×768**, captured login, sources, zone editing, real
monitoring, event review and synthetic replay. The browser test exercised
language switching, source filtering, numeric vertex editing and persistence,
real processing, evidence comparison, review filtering and submission, and
synthetic start and stop. It checked viewport overflow and visible keyboard
focus. The run reported zero unexpected JavaScript, console or HTTP errors.
The expected anonymous session probe returns 401 before login.

Measured text contrast was 13.90:1 for primary text on the surface, 5.03:1
for secondary text on the surface, 4.59:1 for secondary text on the raised
surface, and 8.79:1 for dark text on the primary action.

The offline frontend bundle builds with the existing dependencies. The API
and intelligence pipeline retain their existing contracts. The targeted API
and pipeline suite passed **22 tests**, and the original P5 synthetic browser
smoke passed its review and restart checks.

```powershell
npm --prefix frontend run build
python scripts/validate_p53_browser.py --video artifacts/p5/parking.webm --output artifacts/p53/screens
python -m pytest tests/integration/test_api.py tests/integration/test_pipeline_intelligence.py
```

The browser test uses the optional `.[browser]` extra and Edge. The recording
is the [public P5 parking demo](../docs/control-center.md#reproduce-the-p5-demos-and-benchmark).
Screenshots are delivered separately from the repository.
