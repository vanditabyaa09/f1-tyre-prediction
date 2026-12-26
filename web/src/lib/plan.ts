// Editing a pit-strategy plan in the explorer. Pure functions, tested in tests/plan.test.ts.
import type { Compound, Plan } from "./types";

export const COMPOUNDS: Compound[] = ["SOFT", "MEDIUM", "HARD"];
export const COMPOUND_NAME: Record<Compound, string> = { SOFT: "Soft", MEDIUM: "Medium", HARD: "Hard" };
export const MAX_STOPS = 3;

/** Lap on which each pit stop happens (the last lap of every stint but the final one). */
export function pitLaps(plan: Plan): number[] {
  const laps: number[] = [];
  let lap = 0;
  for (let i = 0; i < plan.length - 1; i++) {
    lap += plan[i][1];
    laps.push(lap);
  }
  return laps;
}

/** Move pit stop `index` to `lap`, keeping both neighbouring stints at least `minStint` long. */
export function movePit(plan: Plan, index: number, lap: number, minStint: number): Plan {
  if (index < 0 || index >= plan.length - 1) return plan;
  const start = plan.slice(0, index).reduce((n, [, l]) => n + l, 0); // laps before this stint
  const end = start + plan[index][1] + plan[index + 1][1]; // last lap of the next stint
  const lo = start + minStint;
  const hi = end - minStint;
  if (lo > hi) return plan;
  const pit = Math.min(hi, Math.max(lo, Math.round(lap)));
  const next = plan.map((s) => [...s] as Plan[number]);
  next[index][1] = pit - start;
  next[index + 1][1] = end - pit;
  return next;
}

export function setCompound(plan: Plan, index: number, compound: Compound): Plan {
  return plan.map(([c, l], i) => [i === index ? compound : c, l]);
}

/** Split the longest stint in two, the new half on a different compound. */
export function addStop(plan: Plan, minStint: number): Plan {
  if (plan.length - 1 >= MAX_STOPS) return plan;
  let longest = 0;
  plan.forEach(([, l], i) => {
    if (l > plan[longest][1]) longest = i;
  });
  const [comp, length] = plan[longest];
  if (length < 2 * minStint) return plan;
  const first = Math.ceil(length / 2);
  const other = comp === "HARD" ? "MEDIUM" : "HARD";
  return [...plan.slice(0, longest), [comp, first], [other, length - first], ...plan.slice(longest + 1)];
}

/** Remove the last pit stop: the final stint joins the one before it. */
export function removeStop(plan: Plan): Plan {
  if (plan.length <= 2) return plan;
  const head = plan.slice(0, -2);
  const [c, a] = plan[plan.length - 2];
  return [...head, [c, a + plan[plan.length - 1][1]]];
}

/** Why a plan breaks the rules or leaves the data the model has seen. */
export function planWarnings(plan: Plan, maxStint: Record<Compound, number>): string[] {
  const warnings: string[] = [];
  if (new Set(plan.map(([c]) => c)).size < 2) warnings.push("F1 rules require at least two different dry compounds.");
  for (const [c, l] of plan)
    if (l > maxStint[c])
      warnings.push(`A ${l}-lap ${COMPOUND_NAME[c]} stint is longer than 99% of real ones (${maxStint[c]}); the prediction is a guess there.`);
  return warnings;
}
