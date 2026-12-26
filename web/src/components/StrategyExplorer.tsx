"use client";

import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import RaceTraceChart, { type TraceLine } from "@/components/RaceTraceChart";
import { Label, Panel, TYRE_COLOR, TYRE_TINT } from "@/components/ui";
import { fetchRace } from "@/lib/data";
import { shortEvent, signed, stopsLabel } from "@/lib/format";
import { addStop, COMPOUND_NAME, COMPOUNDS, MAX_STOPS, movePit, pitLaps, planWarnings, removeStop, setCompound } from "@/lib/plan";
import { describe, lapSeries, planTime, search } from "@/lib/strategy";
import type { Plan, Race, RaceIndexEntry } from "@/lib/types";

function startingPlan(race: Race): Plan {
  const w = race.actual[0];
  if (w?.comparable) return w.plan;
  return (race.best.twoStop ?? race.best.oneStop)!.plan;
}

export default function StrategyExplorer({ races, initialSlug }: { races: RaceIndexEntry[]; initialSlug: string }) {
  const [slug, setSlug] = useState(initialSlug);
  const [race, setRace] = useState<Race | null>(null);
  const [plan, setPlan] = useState<Plan>([]);
  const [pitLoss, setPitLoss] = useState(25);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    fetchRace(slug)
      .then((r) => {
        if (!live) return;
        setRace(r);
        setPlan(startingPlan(r));
        setPitLoss(Math.round(r.pitLoss * 10) / 10);
        setError(null);
      })
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [slug]);

  const result = useMemo(() => (race ? search(race, pitLoss, 5) : null), [race, pitLoss]);

  return (
    <div className="flex flex-col gap-5">
      <p className="max-w-3xl text-lg leading-relaxed text-ink-2">
        Pick a race, then drag the pit stops and change tyres. The model prices every lap of your plan and compares it
        with the fastest of {race ? race.plansSearched.toLocaleString("en-US") : "~17,000"} legal plans, searched in your browser.
      </p>
      {error && <p className="text-accent-text">Could not load this race: {error}</p>}
      <div className="flex flex-wrap items-start gap-6">
        <Panel className="flex min-w-0 flex-[1_1_340px] flex-col gap-6 p-5">
          <label className="flex flex-col gap-1.5">
            <Label>RACE</Label>
            <select
              value={slug}
              onChange={(e) => setSlug(e.target.value)}
              className="min-h-12 border-[1.5px] border-ink bg-white px-3 text-[17px] text-ink"
            >
              {[2024, 2023].map((year) => (
                <optgroup key={year} label={String(year)}>
                  {races.filter((r) => r.year === year).map((r) => (
                    <option key={r.slug} value={r.slug}>
                      {r.year} {shortEvent(r.event)} · {r.totalLaps} laps
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
          {race && plan.length > 0 && (
            <PlanEditor race={race} plan={plan} onChange={setPlan} best={result?.ranked[0]?.plan} />
          )}
          {race && (
            <label className="flex flex-col gap-1.5">
              <span className="flex justify-between">
                <Label>PIT-STOP TIME LOSS</Label>
                <span className="font-mono text-xs">{pitLoss.toFixed(1)} s</span>
              </span>
              <input
                type="range" min={15} max={35} step={0.1} value={pitLoss}
                onChange={(e) => setPitLoss(Number(e.target.value))}
                className="h-8 w-full accent-accent"
                aria-describedby="pit-loss-note"
              />
              <span id="pit-loss-note" className="text-sm text-ink-2">
                Measured at this race: {race.pitLoss.toFixed(1)} s.{" "}
                {Math.abs(pitLoss - race.pitLoss) > 0.05 && (
                  <button type="button" className="underline" onClick={() => setPitLoss(Math.round(race.pitLoss * 10) / 10)}>
                    Reset
                  </button>
                )}
              </span>
            </label>
          )}
        </Panel>
        <div className="flex min-w-0 flex-[999_1_620px] flex-col gap-4">
          {race && result && plan.length > 0 ? (
            <Results race={race} plan={plan} pitLoss={pitLoss} result={result} />
          ) : (
            <Panel className="grid min-h-96 place-items-center p-6"><Label>LOADING RACE…</Label></Panel>
          )}
        </div>
      </div>
    </div>
  );
}

function PlanEditor({ race, plan, onChange, best }: { race: Race; plan: Plan; onChange: (p: Plan) => void; best?: Plan }) {
  const bar = useRef<HTMLDivElement>(null);
  const n = race.totalLaps;
  const pits = pitLaps(plan);
  const warnings = planWarnings(plan, race.maxStint);

  const lapAt = (clientX: number) => {
    const rect = bar.current!.getBoundingClientRect();
    return ((clientX - rect.left) / rect.width) * n;
  };
  const onPointerDown = (e: PointerEvent<HTMLButtonElement>) => e.currentTarget.setPointerCapture(e.pointerId);
  const onPointerMove = (i: number) => (e: PointerEvent<HTMLButtonElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) onChange(movePit(plan, i, lapAt(e.clientX), race.minStint));
  };
  const onKey = (i: number) => (e: KeyboardEvent<HTMLButtonElement>) => {
    const step = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
    if (!step) return;
    e.preventDefault();
    onChange(movePit(plan, i, pits[i] + step * (e.shiftKey ? 5 : 1), race.minStint));
  };

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-2">
        <span className="flex justify-between">
          <Label>YOUR PLAN · DRAG THE PIT STOPS</Label>
          <span className="font-mono text-xs">{stopsLabel(plan).toUpperCase()}</span>
        </span>
        <div ref={bar} className="relative flex h-12 touch-none border-[1.5px] border-ink select-none">
          {plan.map(([c, l], i) => (
            <div
              key={i}
              className="flex items-center overflow-hidden px-2 font-mono text-[13px]"
              style={{ width: `${(l / n) * 100}%`, background: TYRE_TINT[c], borderTop: `5px solid ${TYRE_COLOR[c]}` }}
            >
              {c[0]} · {l}
            </div>
          ))}
          {pits.map((lap, i) => (
            <button
              key={i}
              type="button"
              aria-label={`Pit stop ${i + 1}, lap ${lap}. Drag, or use the arrow keys, to move it.`}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove(i)}
              onKeyDown={onKey(i)}
              className="absolute -top-2.5 grid h-[66px] w-11 -translate-x-1/2 cursor-ew-resize place-items-center focus-visible:outline-2 focus-visible:outline-accent"
              style={{ left: `${(lap / n) * 100}%` }}
            >
              <span className="block h-full w-1 bg-accent" />
            </button>
          ))}
        </div>
        <div className="flex justify-between font-mono text-[11px] text-muted">
          <span>L1</span>
          <span>{pits.map((p) => `PIT L${p}`).join(" · ")}</span>
          <span>L{n}</span>
        </div>
      </div>

      <div className="flex flex-col gap-2.5">
        {plan.map(([c, l], i) => (
          <div key={i} className="flex items-center gap-3">
            <span className="flex w-16 shrink-0 flex-col font-mono text-xs leading-tight">
              <span>STINT {i + 1}</span>
              <span className="text-muted">{l} LAPS</span>
            </span>
            <div className="flex gap-1" role="group" aria-label={`Tyre for stint ${i + 1}`}>
              {COMPOUNDS.map((comp) => (
                <button
                  key={comp}
                  type="button"
                  aria-pressed={comp === c}
                  onClick={() => onChange(setCompound(plan, i, comp))}
                  className={`flex min-h-11 items-center gap-1.5 border px-2.5 text-[15px] ${comp === c ? "border-ink bg-ink text-paper" : "border-rule bg-paper"}`}
                >
                  <span aria-hidden="true" className="size-2.5 rounded-full" style={{ background: TYRE_COLOR[comp] }} />
                  {COMPOUND_NAME[comp]}
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" disabled={plan.length - 1 >= MAX_STOPS} onClick={() => onChange(addStop(plan, race.minStint))}
          className="min-h-11 border-[1.5px] border-ink bg-paper px-3.5 font-semibold disabled:opacity-40">
          + Add a stop
        </button>
        <button type="button" disabled={plan.length <= 2} onClick={() => onChange(removeStop(plan))}
          className="min-h-11 border-[1.5px] border-ink bg-paper px-3.5 font-semibold disabled:opacity-40">
          − Remove a stop
        </button>
        {best && (
          <button type="button" onClick={() => onChange(best)}
            className="min-h-11 border-[1.5px] border-ink bg-ink px-3.5 font-semibold text-paper">
            Use the model&apos;s best
          </button>
        )}
      </div>
      {warnings.length > 0 && (
        <ul className="flex flex-col gap-1 border-l-0 text-sm text-accent-text" aria-live="polite">
          {warnings.map((w) => <li key={w}>⚠ {w}</li>)}
        </ul>
      )}
    </div>
  );
}

function Results({ race, plan, pitLoss, result }: { race: Race; plan: Plan; pitLoss: number; result: ReturnType<typeof search> }) {
  const best = result.ranked[0];
  const yourGap = planTime(race, plan, pitLoss) - best.time;
  const winner = race.actual[0];
  const winnerGap = winner?.comparable ? planTime(race, winner.plan, pitLoss) - best.time : null;
  const avgPace = lapSeries(race, best.plan, pitLoss).reduce((a, b) => a + b, 0) / race.totalLaps;
  const lines: TraceLine[] = [{ plan: best.plan, kind: "best" }, { plan, kind: "you" }];
  if (winner?.comparable) lines.push({ plan: winner.plan, kind: "winner" });
  const twoStopShown = result.ranked.some((r) => r.plan.length === 3);
  const rows = [...result.ranked.map((r, i) => ({ ...r, rank: String(i + 1) }))];
  if (!twoStopShown && result.twoStop) rows.push({ ...result.twoStop, gap: result.twoStop.time - best.time, rank: "…" });
  const raceName = `${race.year} ${shortEvent(race.event)}`;

  return (
    <>
      <Panel className="flex flex-col gap-3 p-5">
        <div className="grid grid-cols-[repeat(auto-fit,minmax(170px,1fr))] gap-3 border-b border-rule pb-4" aria-live="polite">
          <div>
            <Label>YOUR PLAN</Label>
            <div className="text-[40px] font-bold leading-tight text-accent">{yourGap < 0.05 ? "Fastest" : signed(yourGap)}</div>
            <div className="text-sm text-ink-2">{describe(plan)}{yourGap >= 0.05 ? ", behind the best" : ", the model's best"}</div>
          </div>
          <div>
            <Label>MODEL&apos;S BEST</Label>
            <div className="text-[40px] font-bold leading-tight">{describe(best.plan)}</div>
            <div className="text-sm text-ink-2">{stopsLabel(best.plan)}, pit on lap {pitLaps(best.plan).join(" & ")}</div>
          </div>
          <div>
            <Label>WINNER · {winner?.driver ?? "—"}</Label>
            <div className="text-[40px] font-bold leading-tight">{winnerGap === null ? "—" : signed(winnerGap)}</div>
            <div className="text-sm text-ink-2">
              {winner ? (winner.comparable ? `${describe(winner.plan)}, ${stopsLabel(winner.plan)}` : "tyres changed under a red flag, not comparable") : ""}
            </div>
          </div>
        </div>
        <div className="flex justify-between font-mono text-xs">
          <span>PREDICTED RACE TRACE · {raceName.toUpperCase()}</span>
          <span className="text-muted">GAP TO AVERAGE PACE</span>
        </div>
        <RaceTraceChart
          race={race} lines={lines} pitLoss={pitLoss} avgPace={avgPace}
          label={`Race trace for ${raceName}: your plan ${yourGap < 0.05 ? "is the fastest" : `finishes ${yourGap.toFixed(1)} seconds behind`} the model's best plan.`}
        />
        <div className="flex flex-wrap gap-x-5 gap-y-1.5 text-sm">
          <Key color="#E2571C">Your plan</Key>
          <Key color="#0F2740">Model&apos;s best</Key>
          {winner?.comparable && <Key color="#6A7F93" dashed>{winner.driver}&apos;s actual (won)</Key>}
          <span className="text-muted">Drops are pit stops; climbing back is fresh tyres paying off.</span>
        </div>
      </Panel>
      <Panel>
        <div className="border-b border-rule px-4 py-3 font-mono text-xs">TABLE 1 — FASTEST PLANS FOR THIS RACE</div>
        <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-0 text-[15px]">
          <thead>
            <tr className="font-mono text-[11px] text-muted">
              {["RANK", "PLAN", "STOPS", "GAP"].map((h) => (
                <th key={h} scope="col" className={`border-b-[1.5px] border-ink px-4 py-2 text-left font-medium ${h === "STOPS" ? "hidden sm:table-cell" : ""}`}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="font-mono">
            {rows.map((r) => (
              <tr key={describe(r.plan)}>
                <th scope="row" className="border-b border-[#C5D0DA] px-4 py-2 text-left font-medium">{r.rank}</th>
                <td className="border-b border-[#C5D0DA] px-4 py-2 whitespace-nowrap">{describe(r.plan)}</td>
                <td className="hidden border-b border-[#C5D0DA] px-4 py-2 sm:table-cell">{r.plan.length - 1}</td>
                <td className="border-b border-[#C5D0DA] px-4 py-2 whitespace-nowrap">{signed(r.gap)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        </div>
      </Panel>
    </>
  );
}

function Key({ color, dashed, children }: { color: string; dashed?: boolean; children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-2">
      <span className="w-5" style={dashed ? { borderTop: `2px dashed ${color}` } : { height: 3, background: color }} />
      {children}
    </span>
  );
}
