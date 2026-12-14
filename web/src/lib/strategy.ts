// Pit-strategy search, a port of src/strategy.py. Runs in the browser on the
// exported lap-time table. Kept free of runtime imports so Node can test it
// directly (node --test), with no test framework installed.
import type { Compound, Plan, Race } from "./types";

export interface Rules {
  totalLaps: number;
  minStint: number;
  maxStint: Record<Compound, number>;
  compounds: Compound[];
}

/** Race time of a plan: predicted lap times + one pit loss per stop. */
export function planTime(race: Pick<Race, "cost" | "pitLoss">, plan: Plan, pitLoss = race.pitLoss): number {
  let total = 0;
  let lap = 1;
  for (const [comp, length] of plan) {
    const rows = race.cost[comp];
    for (let age = 1; age <= length; age++) total += rows[lap + age - 2][age - 1];
    lap += length;
  }
  return total + (plan.length - 1) * pitLoss;
}

/** Predicted time of every lap, with the pit loss added on each pit-in lap. */
export function lapSeries(race: Pick<Race, "cost" | "pitLoss">, plan: Plan, pitLoss = race.pitLoss): number[] {
  const times: number[] = [];
  let lap = 1;
  plan.forEach(([comp, length], i) => {
    const rows = race.cost[comp];
    for (let age = 1; age <= length; age++) times.push(rows[lap + age - 2][age - 1]);
    lap += length;
    if (i < plan.length - 1) times[times.length - 1] += pitLoss;
  });
  return times;
}

/** Gap to a constant average pace after each lap (the "race trace"). */
export function raceTrace(race: Pick<Race, "cost" | "pitLoss">, plan: Plan, avgPace: number, pitLoss = race.pitLoss): number[] {
  let cum = 0;
  return lapSeries(race, plan, pitLoss).map((t, i) => {
    cum += t;
    return (i + 1) * avgPace - cum;
  });
}

/** Is this plan allowed? Full distance, stint limits, at least two compounds. */
export function isLegal(rules: Rules, plan: Plan): boolean {
  if (plan.length < 2) return false;
  if (new Set(plan.map(([c]) => c)).size < 2) return false;
  let laps = 0;
  for (const [comp, length] of plan) {
    if (!Number.isInteger(length) || length < rules.minStint || length > rules.maxStint[comp]) return false;
    laps += length;
  }
  return laps === rules.totalLaps;
}

/** Every legal 1- and 2-stop plan, in the same order as the Python version. */
export function enumeratePlans(rules: Rules): Plan[] {
  const { totalLaps: n, minStint: lo, maxStint: hi, compounds } = rules;
  const ok = (c: Compound, l: number) => l >= lo && l <= hi[c];
  const plans: Plan[] = [];
  for (const c1 of compounds)
    for (const c2 of compounds) {
      if (c1 === c2) continue;
      for (let l1 = lo; l1 <= n - lo; l1++) {
        const l2 = n - l1;
        if (ok(c1, l1) && ok(c2, l2)) plans.push([[c1, l1], [c2, l2]]);
      }
    }
  for (const c1 of compounds)
    for (const c2 of compounds)
      for (const c3 of compounds) {
        if (new Set([c1, c2, c3]).size < 2) continue;
        for (let l1 = lo; l1 <= n - 2 * lo; l1++)
          for (let l2 = lo; l2 <= n - l1 - lo; l2++) {
            const l3 = n - l1 - l2;
            if (ok(c1, l1) && ok(c2, l2) && ok(c3, l3)) plans.push([[c1, l1], [c2, l2], [c3, l3]]);
          }
      }
  return plans;
}

export interface SearchResult {
  count: number;
  oneStop: { plan: Plan; time: number } | null;
  twoStop: { plan: Plan; time: number } | null;
  ranked: { plan: Plan; time: number; gap: number }[]; // fastest first, top `keep`
}

/** Search every legal plan. Pass a different pitLoss to ask "what if?". */
export function search(race: Race, pitLoss = race.pitLoss, keep = 10): SearchResult {
  const plans = enumeratePlans(race);
  const scored = plans.map((plan) => ({ plan, time: planTime(race, plan, pitLoss) }));
  scored.sort((a, b) => a.time - b.time);
  const fastest = scored.length ? scored[0].time : 0;
  const bestWith = (stops: number) => scored.find((s) => s.plan.length === stops + 1) ?? null;
  return {
    count: scored.length,
    oneStop: bestWith(1),
    twoStop: bestWith(2),
    ranked: scored.slice(0, keep).map((s) => ({ ...s, gap: s.time - fastest })),
  };
}

/** "S 17 → H 20 → S 20" */
export function describe(plan: Plan): string {
  return plan.map(([c, n]) => `${c[0]} ${n}`).join(" → ");
}
