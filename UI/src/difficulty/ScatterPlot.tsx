import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { TIER_COLORS, TIER_LEGEND } from "../filters/catalogFilters";
import type { DifficultyCluster, DifficultySample } from "./types";
import { axisLabel, extent } from "./axes";
import type { AxisSpec } from "./types";

/** Sequential: low SDR / hard → high SDR / easy (blue–orange; deuteranopia-safe). */
const SDR_STOPS: [number, string][] = [
  [0, "#d55e00"],
  [0.35, "#f0e442"],
  [0.65, "#56b4e9"],
  [1, "#0072b2"],
];

const MARQUEE_MIN_PX = 4;

type Point = {
  sample: DifficultySample;
  x: number;
  y: number;
  colorValue: number | null;
};

type Marquee = { x0: number; y0: number; x1: number; y1: number };

type Props = {
  samples: DifficultySample[];
  clusters: DifficultyCluster[];
  xKey: string;
  yKey: string;
  axes: Record<string, AxisSpec>;
  selectedIds: ReadonlySet<string>;
  focusedId: string | null;
  onSelectionChange: (samples: DifficultySample[]) => void;
  onFocus: (sample: DifficultySample | null) => void;
  /** Continuous feature key, or ``"tier"`` for categorical colors. */
  colorKey?: string;
  showCentroids?: boolean;
  showColorLegend?: boolean;
  /** SVG coordinate system size (default 1000×640). */
  width?: number;
  height?: number;
  pointRadius?: number;
  activePointRadius?: number;
  /** When true, render at width×height CSS px (no stretch-to-fit). */
  fixedPixelSize?: boolean;
  /** Rubber-band multi-select (default true). */
  enableMarquee?: boolean;
  /**
   * Fixed [min, max] domains keyed by feature (typically global metric ranges).
   * When present for xKey/yKey, overrides extent of visible points.
   */
  fixedDomains?: Record<string, [number, number]>;
};

function formatTick(v: number): string {
  const abs = Math.abs(v);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function lerpChannel(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function parseHex(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ];
}

function continuousColor(t: number, stops: [number, string][] = SDR_STOPS): string {
  const x = Math.min(1, Math.max(0, t));
  let i = 0;
  while (i < stops.length - 2 && x > stops[i + 1][0]) i += 1;
  const [t0, c0] = stops[i];
  const [t1, c1] = stops[i + 1];
  const local = t1 === t0 ? 0 : (x - t0) / (t1 - t0);
  const [r0, g0, b0] = parseHex(c0);
  const [r1, g1, b1] = parseHex(c1);
  const r = lerpChannel(r0, r1, local);
  const g = lerpChannel(g0, g1, local);
  const b = lerpChannel(b0, b1, local);
  return `rgb(${r}, ${g}, ${b})`;
}

function sampleKey(sample: DifficultySample): string {
  return `${sample.model}:${sample.id}`;
}

function clientToSvg(
  svg: SVGSVGElement,
  clientX: number,
  clientY: number,
): { x: number; y: number } | null {
  const ctm = svg.getScreenCTM();
  if (!ctm) return null;
  const pt = svg.createSVGPoint();
  pt.x = clientX;
  pt.y = clientY;
  const local = pt.matrixTransform(ctm.inverse());
  return { x: local.x, y: local.y };
}

export default function ScatterPlot({
  samples,
  clusters,
  xKey,
  yKey,
  axes,
  selectedIds,
  focusedId,
  onSelectionChange,
  onFocus,
  colorKey = "tier",
  showCentroids = true,
  showColorLegend = false,
  width = 1000,
  height = 640,
  pointRadius = 5,
  activePointRadius = 7,
  fixedPixelSize = false,
  enableMarquee = true,
  fixedDomains,
}: Props) {
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [marquee, setMarquee] = useState<Marquee | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    moved: boolean;
  } | null>(null);
  const continuous = colorKey !== "tier";

  /** Match container pixels so the SVG fills the map pane (no letterboxing). */
  const [size, setSize] = useState({ w: width, h: height });
  useEffect(() => {
    if (fixedPixelSize) {
      setSize({ w: width, h: height });
      return;
    }
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width: w, height: h } = entry.contentRect;
        if (w > 10 && h > 10) {
          setSize({ w: Math.floor(w), h: Math.floor(h) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [fixedPixelSize, width, height]);

  const plotW = fixedPixelSize ? width : size.w;
  const plotH = fixedPixelSize ? height : size.h;

  const points: Point[] = useMemo(() => {
    const out: Point[] = [];
    for (const sample of samples) {
      const x = sample.features[xKey];
      const y = sample.features[yKey];
      if (typeof x !== "number" || typeof y !== "number" || Number.isNaN(x) || Number.isNaN(y)) {
        continue;
      }
      const colorValue = continuous ? (sample.features[colorKey] ?? null) : null;
      out.push({
        sample,
        x,
        y,
        colorValue: typeof colorValue === "number" && !Number.isNaN(colorValue) ? colorValue : null,
      });
    }
    return out;
  }, [samples, xKey, yKey, colorKey, continuous]);

  const [xMin, xMax] = useMemo(() => {
    const fixed = fixedDomains?.[xKey];
    if (fixed) return fixed;
    return extent(points.map((p) => p.x));
  }, [points, xKey, fixedDomains]);
  const [yMin, yMax] = useMemo(() => {
    const fixed = fixedDomains?.[yKey];
    if (fixed) return fixed;
    return extent(points.map((p) => p.y));
  }, [points, yKey, fixedDomains]);
  const [cMin, cMax] = useMemo(() => {
    const vals = points.map((p) => p.colorValue).filter((v): v is number => v != null);
    if (!vals.length) return [0, 1] as [number, number];
    let lo = Math.min(...vals);
    let hi = Math.max(...vals);
    if (lo === hi) {
      lo -= 1;
      hi += 1;
    }
    return [lo, hi] as [number, number];
  }, [points]);

  const margin = {
    top: 28,
    right: showColorLegend ? (continuous ? 72 : 96) : 20,
    bottom: 44,
    left: 52,
  };
  const innerW = Math.max(1, plotW - margin.left - margin.right);
  const innerH = Math.max(1, plotH - margin.top - margin.bottom);

  const tierLegendItems = useMemo(() => {
    if (continuous) return [];
    const present = new Set(points.map((p) => p.sample.tier));
    const items = TIER_LEGEND.filter((t) => present.has(t.id));
    return items.length ? items : TIER_LEGEND;
  }, [continuous, points]);

  const sx = (v: number) => margin.left + ((v - xMin) / (xMax - xMin || 1)) * innerW;
  const sy = (v: number) => margin.top + (1 - (v - yMin) / (yMax - yMin || 1)) * innerH;

  const xTicks = useMemo(() => {
    const n = 6;
    return Array.from({ length: n }, (_, i) => xMin + ((xMax - xMin) * i) / (n - 1));
  }, [xMin, xMax]);
  const yTicks = useMemo(() => {
    const n = 6;
    return Array.from({ length: n }, (_, i) => yMin + ((yMax - yMin) * i) / (n - 1));
  }, [yMin, yMax]);

  const centroids = useMemo(() => {
    if (!showCentroids) return [];
    return clusters
      .map((c) => {
        const x = c.means[xKey];
        const y = c.means[yKey];
        if (typeof x !== "number" || typeof y !== "number") return null;
        return { cluster: c, x, y };
      })
      .filter(Boolean) as { cluster: DifficultyCluster; x: number; y: number }[];
  }, [clusters, xKey, yKey, showCentroids]);

  const pointFill = (p: Point): string => {
    if (!continuous || p.colorValue == null) {
      return TIER_COLORS[p.sample.tier] ?? "#9aa3b5";
    }
    const t = (p.colorValue - cMin) / (cMax - cMin || 1);
    return continuousColor(t);
  };

  const hoverPoint = points.find((p) => p.sample.id === hoverId) ?? null;
  const focusedPoint =
    points.find((p) => sampleKey(p.sample) === focusedId) ?? null;

  const legendX = plotW - (continuous ? 48 : 88);
  const legendY0 = margin.top + 8;
  const legendH = Math.max(1, innerH - 16);

  const wrapStyle = fixedPixelSize
    ? { width: plotW, height: plotH, flex: "none" as const, minHeight: plotH }
    : undefined;
  const svgStyle = fixedPixelSize
    ? { width: plotW, height: plotH }
    : { width: "100%", height: "100%", display: "block" };

  const hitTestRect = (box: Marquee): DifficultySample[] => {
    const left = Math.min(box.x0, box.x1);
    const right = Math.max(box.x0, box.x1);
    const top = Math.min(box.y0, box.y1);
    const bottom = Math.max(box.y0, box.y1);
    return points
      .filter((p) => {
        const cx = sx(p.x);
        const cy = sy(p.y);
        return cx >= left && cx <= right && cy >= top && cy <= bottom;
      })
      .map((p) => p.sample);
  };

  const endDrag = (e: ReactPointerEvent<SVGSVGElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    setMarquee(null);
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      /* already released */
    }

    const svg = svgRef.current;
    if (!svg) return;
    const end = clientToSvg(svg, e.clientX, e.clientY);
    if (!end) return;

    if (!drag.moved || !enableMarquee) {
      onSelectionChange([]);
      onFocus(null);
      return;
    }

    const box: Marquee = {
      x0: drag.startX,
      y0: drag.startY,
      x1: end.x,
      y1: end.y,
    };
    const selected = hitTestRect(box);
    onSelectionChange(selected);
    onFocus(null);
  };

  const onBgPointerDown = (e: ReactPointerEvent<SVGRectElement>) => {
    if (e.button !== 0) return;
    const svg = svgRef.current;
    if (!svg) return;
    const start = clientToSvg(svg, e.clientX, e.clientY);
    if (!start) return;
    e.preventDefault();
    // Always track pointer so empty click clears; marquee rect only when enableMarquee.
    dragRef.current = {
      pointerId: e.pointerId,
      startX: start.x,
      startY: start.y,
      moved: false,
    };
    if (enableMarquee) {
      setMarquee({ x0: start.x, y0: start.y, x1: start.x, y1: start.y });
    }
    svg.setPointerCapture(e.pointerId);
  };

  const onSvgPointerMove = (e: ReactPointerEvent<SVGSVGElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const svg = svgRef.current;
    if (!svg) return;
    const cur = clientToSvg(svg, e.clientX, e.clientY);
    if (!cur) return;
    const dx = cur.x - drag.startX;
    const dy = cur.y - drag.startY;
    if (!drag.moved && Math.hypot(dx, dy) >= MARQUEE_MIN_PX) {
      drag.moved = true;
    }
    setMarquee({ x0: drag.startX, y0: drag.startY, x1: cur.x, y1: cur.y });
  };

  const onPointPointerDown = (e: ReactPointerEvent<SVGCircleElement>) => {
    e.stopPropagation();
  };

  const onPointClick = (sample: DifficultySample) => {
    onSelectionChange([sample]);
    onFocus(sample);
  };

  const marqueeRect =
    marquee && dragRef.current?.moved
      ? {
          x: Math.min(marquee.x0, marquee.x1),
          y: Math.min(marquee.y0, marquee.y1),
          width: Math.abs(marquee.x1 - marquee.x0),
          height: Math.abs(marquee.y1 - marquee.y0),
        }
      : null;

  return (
    <div
      ref={wrapRef}
      className={fixedPixelSize ? "scatter-wrap scatter-wrap--fixed" : "scatter-wrap"}
      style={wrapStyle}
    >
      <svg
        ref={svgRef}
        className="scatter-svg"
        viewBox={`0 0 ${plotW} ${plotH}`}
        width={fixedPixelSize ? plotW : undefined}
        height={fixedPixelSize ? plotH : undefined}
        style={svgStyle}
        role="img"
        aria-label={`Scatter of ${axisLabel(axes, yKey)} vs ${axisLabel(axes, xKey)}`}
        onPointerMove={onSvgPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        <rect
          x={0}
          y={0}
          width={plotW}
          height={plotH}
          className="scatter-bg"
          onPointerDown={onBgPointerDown}
        />

        {xTicks.map((t) => (
          <line
            key={`vx-${t}`}
            x1={sx(t)}
            x2={sx(t)}
            y1={margin.top}
            y2={margin.top + innerH}
            className="scatter-grid"
          />
        ))}
        {yTicks.map((t) => (
          <line
            key={`hy-${t}`}
            x1={margin.left}
            x2={margin.left + innerW}
            y1={sy(t)}
            y2={sy(t)}
            className="scatter-grid"
          />
        ))}

        <line
          x1={margin.left}
          x2={margin.left + innerW}
          y1={margin.top + innerH}
          y2={margin.top + innerH}
          className="scatter-axis"
        />
        <line
          x1={margin.left}
          x2={margin.left}
          y1={margin.top}
          y2={margin.top + innerH}
          className="scatter-axis"
        />

        {xTicks.map((t) => (
          <text key={`xt-${t}`} x={sx(t)} y={margin.top + innerH + 22} className="scatter-tick" textAnchor="middle">
            {formatTick(t)}
          </text>
        ))}
        {yTicks.map((t) => (
          <text key={`yt-${t}`} x={margin.left - 10} y={sy(t) + 4} className="scatter-tick" textAnchor="end">
            {formatTick(t)}
          </text>
        ))}

        <text
          x={margin.left + innerW / 2}
          y={plotH - 12}
          className="scatter-axis-label"
          textAnchor="middle"
        >
          {axisLabel(axes, xKey)}
        </text>
        <text
          x={20}
          y={margin.top + innerH / 2}
          className="scatter-axis-label"
          textAnchor="middle"
          transform={`rotate(-90 20 ${margin.top + innerH / 2})`}
        >
          {axisLabel(axes, yKey)}
        </text>

        {centroids.map(({ cluster, x, y }) => (
          <g key={`c-${cluster.model}-${cluster.id}`}>
            <circle
              cx={sx(x)}
              cy={sy(y)}
              r={14}
              className="scatter-centroid"
              style={{ stroke: TIER_COLORS[cluster.id] ?? "#7eb6ff" }}
            />
            <text
              x={sx(x)}
              y={sy(y) - 18}
              className="scatter-centroid-label"
              textAnchor="middle"
            >
              {cluster.id} · n={cluster.n}
            </text>
          </g>
        ))}

        {points.map((p) => {
          const key = sampleKey(p.sample);
          const isSelected = selectedIds.has(key);
          const isFocused = focusedId === key;
          const isHover = hoverId === p.sample.id;
          const active = isFocused || isHover;
          const classes = [
            "scatter-point",
            isSelected ? "selected" : "",
            active ? "active" : "",
          ]
            .filter(Boolean)
            .join(" ");
          return (
            <circle
              key={key}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={active || isSelected ? activePointRadius : pointRadius}
              className={classes}
              style={{ fill: pointFill(p) }}
              onMouseEnter={() => setHoverId(p.sample.id)}
              onMouseLeave={() => setHoverId(null)}
              onPointerDown={onPointPointerDown}
              onClick={() => onPointClick(p.sample)}
            >
              <title>
                {`${p.sample.id} (${p.sample.tier})\nvoice_sdr=${(p.sample.features.voice_sdr ?? NaN).toFixed(2)}\n${xKey}=${p.x.toFixed(2)}\n${yKey}=${p.y.toFixed(2)}`}
              </title>
            </circle>
          );
        })}

        {marqueeRect ? (
          <rect
            className="scatter-marquee"
            x={marqueeRect.x}
            y={marqueeRect.y}
            width={marqueeRect.width}
            height={marqueeRect.height}
            pointerEvents="none"
          />
        ) : null}

        {showColorLegend && continuous ? (
          <g className="scatter-color-legend" aria-label={`${axisLabel(axes, colorKey)} color scale`}>
            <defs>
              <linearGradient id="sdr-legend-grad" x1="0" y1="1" x2="0" y2="0">
                {SDR_STOPS.map(([t, c]) => (
                  <stop key={t} offset={`${t * 100}%`} stopColor={c} />
                ))}
              </linearGradient>
            </defs>
            <rect
              x={legendX}
              y={legendY0}
              width={14}
              height={legendH}
              fill="url(#sdr-legend-grad)"
              stroke="#3a455c"
              strokeWidth={1}
              rx={2}
            />
            <text x={legendX + 7} y={legendY0 - 6} className="scatter-tick" textAnchor="middle">
              high
            </text>
            <text
              x={legendX + 7}
              y={legendY0 + legendH + 14}
              className="scatter-tick"
              textAnchor="middle"
            >
              low
            </text>
            <text
              x={legendX - 6}
              y={legendY0 + 10}
              className="scatter-tick"
              textAnchor="end"
            >
              {formatTick(cMax)}
            </text>
            <text
              x={legendX - 6}
              y={legendY0 + legendH}
              className="scatter-tick"
              textAnchor="end"
            >
              {formatTick(cMin)}
            </text>
            <text
              x={legendX + 28}
              y={legendY0 + legendH / 2}
              className="scatter-axis-label"
              textAnchor="middle"
              transform={`rotate(90 ${legendX + 28} ${legendY0 + legendH / 2})`}
            >
              {axisLabel(axes, colorKey)}
            </text>
          </g>
        ) : null}

        {showColorLegend && !continuous ? (
          <g className="scatter-color-legend" aria-label="Source-count tier">
            <text
              x={legendX + 8}
              y={legendY0 + 4}
              className="scatter-axis-label"
              textAnchor="start"
            >
              Tier
            </text>
            {tierLegendItems.map((item, i) => {
              const y = legendY0 + 28 + i * 28;
              return (
                <g key={item.id}>
                  <circle
                    cx={legendX + 8}
                    cy={y}
                    r={6}
                    className="scatter-point"
                    style={{ fill: TIER_COLORS[item.id] ?? "#9aa3b5" }}
                  />
                  <text
                    x={legendX + 22}
                    y={y + 4}
                    className="scatter-tick"
                    textAnchor="start"
                  >
                    {item.label}
                  </text>
                </g>
              );
            })}
          </g>
        ) : null}
      </svg>

      {(hoverPoint || focusedPoint) && (
        <div className="scatter-tooltip" aria-live="polite">
          {(() => {
            const p = hoverPoint ?? focusedPoint!;
            const sdr = p.sample.features.voice_sdr;
            return (
              <>
                <strong>{p.sample.id}</strong>
                <span className={`badge badge-${p.sample.tier}`}>{p.sample.tier}</span>
                {typeof sdr === "number" ? <span>voice_sdr: {sdr.toFixed(2)}</span> : null}
                <span>
                  {xKey}: {p.x.toFixed(2)}
                </span>
                <span>
                  {yKey}: {p.y.toFixed(2)}
                </span>
              </>
            );
          })()}
        </div>
      )}
    </div>
  );
}
