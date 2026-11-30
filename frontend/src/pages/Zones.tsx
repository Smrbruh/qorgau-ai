import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { Source, User, Zone } from "../types";
import { Card, Empty, ErrorBox, Loading } from "../ui";

const ZONE_TYPES: Zone["zone_type"][] = ["NO_STOPPING", "NO_PARKING", "MONITOR_ONLY"];

export function Zones({ user }: { user: User }) {
  const { t } = useI18n();
  const [sources, setSources] = useState<Source[]>([]);
  const [sourceId, setSourceId] = useState("");
  const [loadedSourceId, setLoadedSourceId] = useState("");
  const [zones, setZones] = useState<Zone[]>([]);
  const [draft, setDraft] = useState<number[][]>([]);
  const [name, setName] = useState("");
  const [zoneType, setZoneType] = useState<Zone["zone_type"]>("NO_STOPPING");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(true);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const canEdit = user.role === "admin" || user.role === "operator";

  const source = useMemo(
    () => sources.find((item) => item.id === sourceId) ?? null,
    [sources, sourceId],
  );
  const width = source?.resolution_w || 640;
  const height = source?.resolution_h || 480;

  useEffect(() => {
    void (async () => {
      try {
        const payload = await api.sources();
        setSources(payload.sources);
        if (payload.sources.length > 0) setSourceId(payload.sources[0].id);
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : t("common.error"));
      } finally {
        setLoading(false);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!sourceId) return;
    let current = true;
    setLoadedSourceId("");
    setZones([]);
    setDraft([]);
    setError("");
    void (async () => {
      try {
        const payload = await api.zones(sourceId);
        if (!current) return;
        setZones(payload.zones);
        setLoadedSourceId(sourceId);
      } catch (cause) {
        if (!current) return;
        setError(cause instanceof Error ? cause.message : t("common.error"));
      }
    })();
    return () => { current = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sourceId]);

  function addPoint(event: React.MouseEvent<SVGSVGElement>) {
    if (!canEdit || loadedSourceId !== sourceId) return;
    const matrix = svgRef.current?.getScreenCTM();
    if (!matrix) return;
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    if (x < 0 || x > width || y < 0 || y > height) return;
    setDraft((current) => [...current, [Math.round(x * 10) / 10, Math.round(y * 10) / 10]]);
  }

  function addZone() {
    if (draft.length < 3) {
      setError(t("zones.hint"));
      return;
    }
    if (!name.trim()) {
      setError(t("zones.name"));
      return;
    }
    const zoneId = name.trim().toLowerCase().replace(/[^a-z0-9_.-]+/g, "-").slice(0, 48);
    if (zones.some((zone) => zone.zone_id === zoneId)) {
      setError("zone id already exists");
      return;
    }
    setZones((current) => [
      ...current,
      {
        source_id: sourceId,
        zone_id: zoneId,
        name: name.trim(),
        zone_type: zoneType,
        version: "1",
        points: draft,
        hysteresis_px: 6,
        flow_direction: [1, 0],
        enabled: 1,
      },
    ]);
    setDraft([]);
    setName("");
    setError("");
    setNotice("");
  }

  async function save() {
    setError("");
    try {
      const payload = await api.saveZones(sourceId, zones);
      setNotice(`${t("zones.saved")} (${payload.count})`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }

  function toPoints(points: number[][]): string {
    return points.map((point) => point.join(",")).join(" ");
  }

  if (loading) return <Loading label={t("common.loading")} />;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("zones.title")}</h1>
          <p className="muted">{t("zones.subtitle")}</p>
        </div>
        <label className="inline">
          {t("zones.source")}
          <select value={sourceId} onChange={(event) => setSourceId(event.target.value)}>
            {sources.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
        </label>
      </header>

      {error && <ErrorBox message={error} />}
      {notice && <p className="notice">{notice}</p>}

      {!source ? (
        <Empty>{t("sources.empty")}</Empty>
      ) : (
        <div className="grid-zones">
          <Card title={t("live.preview")}>
            <div className="zone-canvas">
              <img src={`/api/v1/sources/${encodeURIComponent(source.id)}/frame`}
                width={width} height={height} alt="" />
              <svg
                ref={svgRef}
                viewBox={`0 0 ${width} ${height}`}
                onClick={addPoint}
                className={canEdit && loadedSourceId === sourceId ? "drawable" : ""}
              >
                {zones.map((zone) => (
                  <g key={zone.zone_id}>
                    <polygon
                      points={toPoints(zone.points)}
                      className={`zone-polygon type-${zone.zone_type.toLowerCase()}`}
                    />
                    <text x={zone.points[0][0] + 6} y={zone.points[0][1] + 18} className="zone-label">
                      {zone.zone_id}
                    </text>
                  </g>
                ))}
                {draft.length > 0 && (
                  <>
                    <polyline points={toPoints(draft)} className="zone-draft" />
                    {draft.map((point, index) => (
                      <circle key={index} cx={point[0]} cy={point[1]} r={5} className="zone-point" />
                    ))}
                  </>
                )}
              </svg>
            </div>
            <p className="hint">{t("zones.hint")}</p>
          </Card>

          <div className="stack">
            <Card title={t("zones.new")}>
              <div className="stack">
                <label>
                  {t("zones.name")}
                  <input value={name} onChange={(event) => setName(event.target.value)} />
                </label>
                <label>
                  {t("zones.type")}
                  <select
                    value={zoneType}
                    onChange={(event) => setZoneType(event.target.value as Zone["zone_type"])}
                  >
                    {ZONE_TYPES.map((item) => (
                      <option key={item} value={item}>
                        {item === "MONITOR_ONLY" ? t("zones.monitorOnly") : item}
                      </option>
                    ))}
                  </select>
                </label>
                <p className="muted small">
                  {t("zones.points")}: {draft.length}
                </p>
                <div className="row gap">
                  <button
                    className="btn btn-ghost"
                    onClick={() => setDraft((current) => current.slice(0, -1))}
                    disabled={draft.length === 0}
                  >
                    {t("zones.undo")}
                  </button>
                  <button className="btn btn-ghost" onClick={() => setDraft([])}>
                    {t("zones.clear")}
                  </button>
                </div>
                <button className="btn" onClick={addZone} disabled={!canEdit || draft.length < 3}>
                  {t("zones.new")}
                </button>
              </div>
            </Card>

            <Card title={t("zones.existing")}>
              {zones.length === 0 ? (
                <Empty>{t("zones.none")}</Empty>
              ) : (
                <ul className="zone-list">
                  {zones.map((zone) => (
                    <li key={zone.zone_id}>
                      <div>
                        <strong>{zone.name}</strong>
                        <span className="muted small"> · {zone.zone_type}</span>
                      </div>
                      <button
                        className="btn btn-ghost btn-small"
                        onClick={() =>
                          setZones((current) =>
                            current.filter((item) => item.zone_id !== zone.zone_id),
                          )
                        }
                        disabled={!canEdit}
                      >
                        {t("zones.remove")}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              <button
                className="btn btn-primary"
                onClick={() => void save()}
                disabled={!canEdit || loadedSourceId !== sourceId}
              >
                {t("zones.save")}
              </button>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
