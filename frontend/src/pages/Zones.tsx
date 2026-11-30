import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { useI18n, type TranslationKey } from "../i18n";
import type { Source, User, Zone } from "../types";
import { Badge, Card, Empty, ErrorBox, Loading } from "../ui";

const ZONE_TYPES: Record<Zone["zone_type"], TranslationKey> = {
  NO_STOPPING: "zones.noStopping", NO_PARKING: "zones.noParking", MONITOR_ONLY: "zones.monitorOnly",
};
const pointsText = (points: number[][]) => points.map((point) => point.join(",")).join(" ");

export function Zones({ user }: { user: User }) {
  const { t } = useI18n();
  const [sources, setSources] = useState<Source[]>([]);
  const [sourceId, setSourceId] = useState("");
  const [loaded, setLoaded] = useState("");
  const [zones, setZones] = useState<Zone[]>([]);
  const [draft, setDraft] = useState<number[][]>([]);
  const [name, setName] = useState("");
  const [identifier, setIdentifier] = useState("");
  const [zoneType, setZoneType] = useState<Zone["zone_type"]>("NO_STOPPING");
  const [editing, setEditing] = useState<Zone>();
  const [vertex, setVertex] = useState<number>();
  const [coords, setCoords] = useState(["", ""]);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [query, setQuery] = useState(0);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [frameError, setFrameError] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragged = useRef<number>();
  const canEdit = user.role === "admin" || user.role === "operator";
  const source = sources.find((item) => item.id === sourceId);
  const width = source?.resolution_w || 640;
  const height = source?.resolution_h || 480;
  const ready = canEdit && loaded === sourceId && Boolean(sourceId) && !saving;

  useEffect(() => {
    let current = true;
    setLoading(true);
    void api.sources().then((payload) => {
      if (!current) return;
      setSources(payload.sources);
      setSourceId((id) => payload.sources.some((item) => item.id === id) ? id : payload.sources[0]?.id ?? "");
    }).catch((cause) => { if (current) setError(cause instanceof Error ? cause.message : t("common.error")); })
      .finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [query, t]);

  useEffect(() => {
    if (!sourceId) return;
    let current = true;
    setLoaded("");
    setZones([]);
    resetDraft();
    setDirty(false);
    setError("");
    setNotice("");
    setFrameError(false);
    void api.zones(sourceId).then((payload) => {
      if (current) { setZones(payload.zones); setLoaded(sourceId); }
    }).catch((cause) => { if (current) setError(cause instanceof Error ? cause.message : t("common.error")); });
    return () => { current = false; };
    // Changing the source or explicitly reloading resets its local draft.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sourceId, query]);

  function resetDraft() {
    setDraft([]); setName(""); setIdentifier(""); setEditing(undefined);
    setVertex(undefined); setCoords(["", ""]); setZoneType("NO_STOPPING");
  }

  function position(clientX: number, clientY: number): number[] | undefined {
    const matrix = svgRef.current?.getScreenCTM();
    if (!matrix) return;
    const { x, y } = new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse());
    if (x < 0 || x > width || y < 0 || y > height) return;
    return [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
  }

  function chooseVertex(index: number, point = draft[index]) {
    setVertex(index);
    setCoords(point.map(String));
  }

  function addCoordinate() {
    const point = coords.map(Number);
    if (!ready) return;
    if (coords.some((value) => value.trim() === "") || !point.every(Number.isFinite) ||
      point[0] < 0 || point[0] > width || point[1] < 0 || point[1] > height) {
      setError(t("zones.invalidCoordinates"));
      return;
    }
    if (vertex == null) setDraft((current) => [...current, point]);
    else setDraft((current) => current.map((value, index) => index === vertex ? point : value));
    setVertex(undefined);
    setCoords(["", ""]);
    setError("");
  }

  function editZone(zone: Zone) {
    setEditing(zone);
    setName(zone.name);
    setIdentifier(zone.zone_id);
    setZoneType(zone.zone_type);
    setDraft(zone.points.map((point) => [...point]));
    setVertex(undefined);
    setCoords(["", ""]);
  }

  function stageZone() {
    if (!ready || draft.length < 3 || !name.trim()) return;
    const id = editing?.zone_id || identifier.trim() || name.trim().toLowerCase().replace(/[^a-z0-9_.-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48);
    if (!/^[a-zA-Z0-9_.-]+$/.test(id)) { setError(t("zones.invalidName")); return; }
    if (!editing && zones.some((zone) => zone.zone_id === id)) { setError(t("zones.idConflict")); return; }
    const zone: Zone = {
      source_id: sourceId, zone_id: id, name: name.trim(), zone_type: zoneType,
      version: editing?.version ?? "1", points: draft,
      hysteresis_px: editing?.hysteresis_px ?? 6,
      flow_direction: editing ? editing.flow_direction : [1, 0], enabled: editing?.enabled ?? 1,
    };
    setZones((current) => editing ? current.map((item) => item.zone_id === id ? zone : item) : [...current, zone]);
    setDirty(true);
    setNotice(""); setError(""); resetDraft();
  }

  async function save() {
    if (!ready || !dirty) return;
    setSaving(true);
    setError("");
    try {
      const payload = await api.saveZones(sourceId, zones);
      setDirty(false);
      setNotice(`${t("zones.saved")} (${payload.count})`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    } finally {
      setSaving(false);
    }
  }

  return <div className="page">
    <header className="page-head"><h1>{t("zones.title")}</h1>
      <div className="row gap">
        {dirty && <Badge tone="warn">{t("zones.unsaved")}</Badge>}
        <button className="btn btn-primary" onClick={() => void save()} disabled={!ready || !dirty}>{t("zones.save")}</button>
      </div>
    </header>
    {error && <ErrorBox message={error} onRetry={() => {
      if ((!dirty && draft.length === 0) || window.confirm(t("zones.unsaved"))) setQuery((value) => value + 1);
    }} />}
    {notice && <p className="notice" role="status">{notice}</p>}
    <div className="toolbar session-toolbar">
      <label>{t("zones.source")}<select value={sourceId} disabled={saving} onChange={(event) => {
        if ((!dirty && draft.length === 0) || window.confirm(t("zones.unsaved"))) setSourceId(event.target.value);
      }}>
        {sources.length === 0 && <option value="">{t("sources.empty")}</option>}
        {sources.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
      {source && <span className="muted small">{width} × {height} px</span>}
    </div>
    {loading ? <Loading label={t("common.loading")} /> : !source ? <Empty>{t("sources.empty")}</Empty> :
      <div className="grid-zones">
        <Card title={t("live.preview")} className="video-panel">
          {frameError ? <ErrorBox message={t("zones.previewError")} onRetry={() => setFrameError(false)} /> :
          <div className="zone-canvas">
            <img src={`/api/v1/sources/${encodeURIComponent(source.id)}/frame`} width={width} height={height} alt="" onError={() => setFrameError(true)}/>
            <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className={ready ? "drawable" : ""}
              aria-hidden="true"
              onClick={(event) => { const point = ready && position(event.clientX, event.clientY); if (point) setDraft((value) => [...value, point]); }}
              onPointerMove={(event) => {
                const index = dragged.current;
                const point = ready && position(event.clientX, event.clientY);
                if (index != null && point) {
                  setDraft((value) => value.map((old, item) => item === index ? point : old));
                  chooseVertex(index, point);
                }
              }}
              onPointerUp={() => { dragged.current = undefined; }}
              onPointerCancel={() => { dragged.current = undefined; }}>
              {zones.filter((zone) => zone.zone_id !== editing?.zone_id).map((zone) => <g key={zone.zone_id}>
                <polygon points={pointsText(zone.points)} className={`zone-polygon type-${zone.zone_type.toLowerCase()}`} />
                <text x={zone.points[0][0] + 6} y={zone.points[0][1] + 18} className="zone-label">{zone.zone_id}</text>
              </g>)}
              {draft.length > 0 && <>
                {draft.length > 2 ? <polygon points={pointsText(draft)} className="zone-draft" /> : <polyline points={pointsText(draft)} className="zone-draft" />}
                {draft.map(([x, y], index) => <circle key={index} cx={x} cy={y} r={vertex === index ? 9 : 6}
                  className="zone-point" onClick={(event) => event.stopPropagation()}
                  onPointerDown={(event) => {
                    if (!ready) return;
                    event.stopPropagation();
                    event.currentTarget.setPointerCapture(event.pointerId);
                    dragged.current = index; chooseVertex(index);
                  }} />)}
              </>}
            </svg>
          </div>}
          <p className="hint panel-note">{t("zones.hint")}</p>
        </Card>
        <div className="stack">
          <Card title={t("zones.existing")}>
            {loaded !== sourceId ? <Loading label={t("common.loading")} /> : zones.length === 0 ? <Empty>{t("zones.none")}</Empty> :
              <ul className="zone-list">{zones.map((zone) => <li key={zone.zone_id}>
                <div><strong>{zone.name}</strong><div className="muted small">{t(ZONE_TYPES[zone.zone_type])} · {zone.points.length} {t("zones.points").toLowerCase()}</div></div>
                {canEdit && <div className="row gap">
                  <button className="btn btn-small" disabled={!ready} onClick={() => editZone(zone)}>{t("zones.edit")}</button>
                  <button className="btn btn-small btn-ghost" disabled={!ready} onClick={() => {
                    setZones((current) => current.filter((item) => item.zone_id !== zone.zone_id));
                    if (editing?.zone_id === zone.zone_id) resetDraft();
                    setDirty(true); setNotice("");
                  }}>{t("zones.remove")}</button>
                </div>}
              </li>)}</ul>}
          </Card>
          {canEdit && <Card title={t(editing ? "zones.edit" : "zones.new")}>
            <div className="stack">
              <label>{t("zones.name")}<input disabled={!ready} value={name} onChange={(event) => setName(event.target.value)} /></label>
              <div className="form-grid">
                <label>{t("zones.identifier")}<input disabled={!ready || Boolean(editing)} value={identifier} maxLength={64} onChange={(event) => setIdentifier(event.target.value)} /></label>
                <label>{t("zones.type")}<select disabled={!ready} value={zoneType} onChange={(event) => setZoneType(event.target.value as Zone["zone_type"])}>
                  {Object.entries(ZONE_TYPES).map(([id, label]) => <option key={id} value={id}>{t(label)}</option>)}
                </select></label>
              </div>
              <div className="row gap">
                <span className="muted">{t("zones.points")} {draft.length}</span>
                {draft.map((point, index) => <button key={index} className="btn btn-small" aria-pressed={vertex === index}
                  aria-label={`${t("zones.vertex")} ${index + 1}: ${point.join(", ")}`} disabled={!ready} onClick={() => chooseVertex(index)}>{index + 1}</button>)}
              </div>
              <div className="coords">
                {coords.map((value, index) => <label key={index}>{t(index === 0 ? "zones.x" : "zones.y")}
                  <input type="number" step="any" min="0" max={index === 0 ? width : height} value={value} disabled={!ready}
                    onChange={(event) => setCoords((current) => current.map((part, i) => i === index ? event.target.value : part))} />
                </label>)}
                <button className="btn btn-small" disabled={!ready || coords.some((value) => !value)} onClick={addCoordinate}>
                  {t(vertex == null ? "zones.addPoint" : "common.save")}
                </button>
              </div>
              <div className="row gap">
                <button className="btn btn-small btn-ghost" disabled={!ready || draft.length === 0} onClick={() => {
                  setDraft((current) => current.slice(0, -1)); setVertex(undefined); setCoords(["", ""]);
                }}>{t("zones.undo")}</button>
                <button className="btn btn-small btn-ghost" disabled={!ready} onClick={resetDraft}>{t(editing ? "common.cancel" : "zones.clear")}</button>
                <button className="btn" onClick={stageZone} disabled={!ready || draft.length < 3 || !name.trim()}>{t(editing ? "zones.update" : "zones.new")}</button>
              </div>
            </div>
          </Card>}
        </div>
      </div>}
  </div>;
}
