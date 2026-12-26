"use client";

import { useState } from "react";
import { Label, Panel, TYRE_COLOR, TyreIcon } from "@/components/ui";
import { linePath, scale } from "@/lib/chart";
import { COMPOUND_NAME, COMPOUNDS } from "@/lib/plan";
import type { ModelData } from "@/lib/types";
import { useWidth } from "@/lib/useWidth";

export interface CircuitOption {
  location: string;
  name: string; // e.g. "Bahrain"
}

const L = 36, R = 44, T = 14, B = 28;

export default function WearExplorer({ model, circuits, initial }: { model: ModelData; circuits: CircuitOption[]; initial: string }) {
  const [loc, setLoc] = useState(initial);
  const [showAll, setShowAll] = useState(false);
  const [box, W] = useWidth<HTMLDivElement>(600);
  const H = W < 520 ? 230 : 280;
  const current = circuits.find((c) => c.location === loc)!;
  const curves = model.curvesByCircuit[loc];
  const extra = model.circuitExtraWear[loc] ?? 0;
  const maxAge = Math.max(...COMPOUNDS.map((c) => Math.max(model.curves[c].length, curves[c].length)));
  const maxLoss = Math.max(2, ...COMPOUNDS.flatMap((c) => [...model.curves[c], ...curves[c]]));
  const x = scale(1, maxAge, L, W - R);
  const y = scale(0, Math.ceil(maxLoss * 2) / 2, H - B, T);
  const path = (vals: number[]) => linePath(vals.map((_, i) => x(i + 1)), vals.map(y));
  const yTicks = Array.from({ length: Math.ceil(maxLoss * 2) / 2 / 0.5 + 1 }, (_, i) => i * 0.5);
  const missing = COMPOUNDS.filter((c) => curves[c].length === 0);
  const visible = showAll ? circuits : circuits.slice(0, 8);
  const rate = (c: string) => model.linear[`TyreLife_${c[0]}${c.slice(1).toLowerCase()}`] + extra;

  return (
    <div className="flex flex-wrap items-start gap-6">
      <div className="flex min-w-0 flex-[1_1_340px] flex-col gap-5">
        <p className="text-lg leading-relaxed text-ink-2">
          Raw lap times hide tyre wear: the car burns about 1.5 kg of fuel a lap and gets faster at the same time. With
          fuel separated out, every compound loses time steadily, and some circuits are far harsher than others.
        </p>
        <div className="flex flex-col gap-2">
          <Label>CIRCUIT · HARSHEST FIRST</Label>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Circuit">
            {visible.map((c) => (
              <button
                key={c.location} type="button" aria-pressed={c.location === loc} onClick={() => setLoc(c.location)}
                className={`min-h-11 border px-3 text-[15px] ${c.location === loc ? "border-ink bg-ink text-paper" : "border-rule bg-paper"}`}
              >
                {c.name}
              </button>
            ))}
            {!showAll && (
              <button type="button" onClick={() => setShowAll(true)} className="min-h-11 border border-rule bg-paper px-3 text-[15px]">
                + {circuits.length - visible.length} more
              </button>
            )}
          </div>
        </div>
        <Panel className="grid grid-cols-[auto_1fr_auto] items-center gap-3 p-4 text-base">
          {COMPOUNDS.map((c) => (
            <div key={c} className="contents">
              <TyreIcon compound={c} />
              <span>{COMPOUND_NAME[c]}</span>
              <span className="font-mono">{rate(c) >= 0 ? "+" : "−"}{Math.abs(rate(c)).toFixed(3)} s / lap</span>
            </div>
          ))}
        </Panel>
        <p className="text-[15px] leading-relaxed text-ink-2">
          Wear per lap of tyre age at {current.name}: the average rate {extra >= 0 ? "plus" : "minus"}{" "}
          {Math.abs(extra).toFixed(3)} s for this circuit.
        </p>
      </div>
      <Panel className="flex min-w-0 flex-[999_1_560px] flex-col gap-2.5 p-5">
        <div className="flex justify-between font-mono text-xs">
          <span>TIME LOST VS A NEW TYRE · {current.name.toUpperCase()}</span>
          <span className="text-muted">FUEL HELD CONSTANT</span>
        </div>
        <div ref={box} className="w-full">
        <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="block h-auto w-full" role="img"
          aria-label={`Tyre wear at ${current.name} compared with the average circuit.`}>
          {yTicks.map((v) => (
            <g key={v}>
              <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={v === 0 ? "#0F2740" : "#D8E0E7"} strokeWidth={v === 0 ? 1 : 0.8} />
              <text x={L - 6} y={y(v) + 3} textAnchor="end" className="font-mono" fontSize="10" fill="#4F6478">{v === 0 ? "0" : v.toFixed(1)}</text>
            </g>
          ))}
          {[10, 20, 30, 40].filter((a) => a <= maxAge).map((a) => (
            <text key={a} x={x(a)} y={H - 8} textAnchor="middle" className="font-mono" fontSize="10" fill="#4F6478">{a}</text>
          ))}
          <text x={W - 2} y={H - 8} textAnchor="end" className="font-mono" fontSize="10" fill="#4F6478">LAPS OLD</text>
          {COMPOUNDS.map((c) => (
            <path key={`avg-${c}`} d={path(model.curves[c])} fill="none" stroke={TYRE_COLOR[c]} strokeWidth="1.2" strokeDasharray="3 3" />
          ))}
          {COMPOUNDS.filter((c) => curves[c].length).map((c) => (
            <g key={`loc-${c}`}>
              <path d={path(curves[c])} fill="none" stroke={TYRE_COLOR[c]} strokeWidth="2.6" />
              <text x={x(curves[c].length) + 4} y={y(curves[c].at(-1)!) + 3} className="font-mono" fontSize="10" fill="#0F2740">
                {c}
              </text>
            </g>
          ))}
        </svg>
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-1.5 text-sm">
          <span className="flex items-center gap-2"><span className="h-[3px] w-5 bg-ink" />Solid: {current.name}</span>
          <span className="flex items-center gap-2"><span className="w-5 border-t-2 border-dashed border-ink" />Dashed: average of all circuits</span>
          {missing.length > 0 && (
            <span className="text-muted">{missing.map((c) => COMPOUND_NAME[c]).join(", ")}: too few laps here to draw</span>
          )}
        </div>
      </Panel>
    </div>
  );
}
