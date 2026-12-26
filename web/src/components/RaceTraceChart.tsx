"use client";

import { linePath, scale } from "@/lib/chart";
import { pitLaps } from "@/lib/plan";
import { raceTrace } from "@/lib/strategy";
import type { Plan, Race } from "@/lib/types";
import { useWidth } from "@/lib/useWidth";

export interface TraceLine {
  plan: Plan;
  kind: "you" | "best" | "winner";
}

const STYLE = {
  you: { stroke: "#E2571C", width: 2.6, dash: undefined },
  best: { stroke: "#0F2740", width: 2, dash: undefined },
  winner: { stroke: "#6A7F93", width: 1.6, dash: "4 3" },
} as const;

const L = 40, R = 8, T = 26, B = 26;

/** Race trace: each plan's gap to a constant average pace (the best plan's), lap by lap. */
export default function RaceTraceChart({ race, lines, pitLoss, avgPace, label }: {
  race: Race; lines: TraceLine[]; pitLoss: number; avgPace: number; label: string;
}) {
  const [box, W] = useWidth<HTMLDivElement>(760);
  const H = W < 520 ? 230 : 300;
  const n = race.totalLaps;
  const traces = lines.map((l) => ({ ...l, ys: raceTrace(race, l.plan, avgPace, pitLoss) }));
  const all = traces.flatMap((t) => t.ys);
  const lo = Math.min(...all, -10);
  const hi = Math.max(...all, 2);
  const x = scale(1, n, L, W - R);
  const y = scale(hi, lo, T, H - B);
  const step = Math.abs(lo) > 60 ? 20 : 10;
  const ticks: number[] = [];
  for (let v = 0; v >= lo; v -= step) ticks.push(v);
  const laps = Array.from({ length: n }, (_, i) => x(i + 1));
  const you = traces.find((t) => t.kind === "you");
  const best = traces.find((t) => t.kind === "best");
  const marks = [
    ...(you ? pitLaps(you.plan).map((lap) => ({ lap, text: `YOU · L${lap}`, color: "#B8410E" })) : []),
    ...(best ? pitLaps(best.plan).map((lap) => ({ lap, text: `BEST · L${lap}`, color: "#0F2740" })) : []),
  ];

  return (
    <div ref={box} className="w-full">
    <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="block w-full h-auto" role="img" aria-label={label}>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={v === 0 ? "#0F2740" : "#D8E0E7"} strokeWidth={v === 0 ? 1 : 0.8} />
          <text x={L - 6} y={y(v) + 3} textAnchor="end" className="font-mono" fontSize="10" fill="#4F6478">
            {v === 0 ? "0 s" : v}
          </text>
        </g>
      ))}
      {marks.map((m, i) => (
        <g key={`${m.text}-${i}`}>
          <line x1={x(m.lap)} x2={x(m.lap)} y1={T - 8} y2={H - B} stroke={m.color} strokeWidth="0.7" strokeDasharray="2 2" />
          <text x={x(m.lap) + 4} y={m.color === "#0F2740" ? T - 12 : T + 2} className="font-mono" fontSize="10" fill={m.color}>
            {m.text}
          </text>
        </g>
      ))}
      {[...traces].sort((a, b) => (a.kind === "you" ? 1 : b.kind === "you" ? -1 : 0)).map((t) => (
        <path key={t.kind} d={linePath(laps, t.ys.map(y))} fill="none" stroke={STYLE[t.kind].stroke}
          strokeWidth={STYLE[t.kind].width} strokeDasharray={STYLE[t.kind].dash} strokeLinejoin="round" />
      ))}
      <text x={L} y={H - 6} className="font-mono" fontSize="10" fill="#4F6478">LAP 1</text>
      <text x={W - R} y={H - 6} textAnchor="end" className="font-mono" fontSize="10" fill="#4F6478">LAP {n}</text>
    </svg>
    </div>
  );
}
