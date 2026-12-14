// Run with: npm test   (Node's built-in test runner; Node >= 23 runs TypeScript directly)
// Checks the browser search against the Python results exported for every race.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, enumeratePlans, isLegal, lapSeries, planTime, raceTrace, search } from "../src/lib/strategy.ts";
import type { Plan, Race, RaceIndex } from "../src/lib/types.ts";

const DATA = join(import.meta.dirname, "..", "public", "data");
const index: RaceIndex = JSON.parse(readFileSync(join(DATA, "races", "index.json"), "utf8"));
const load = (slug: string): Race => JSON.parse(readFileSync(join(DATA, "races", `${slug}.json`), "utf8"));
const bahrain = load("2024-sakhir");

test("index lists 41 races", () => {
  assert.equal(index.races.length, 41);
});

test("same plan count and best times as Python, for every race", () => {
  for (const entry of index.races) {
    const race = load(entry.slug);
    const r = search(race);
    assert.equal(r.count, race.plansSearched, `${race.slug}: plan count`);
    for (const key of ["oneStop", "twoStop"] as const) {
      const py = race.best[key];
      const js = r[key];
      assert.equal(js === null, py === null, `${race.slug} ${key}: existence`);
      if (py && js) assert.ok(Math.abs(js.time - py.time) < 0.01, `${race.slug} ${key}: ${js.time} vs ${py.time}`);
    }
  }
});

test("winner's plan gap matches Python", () => {
  for (const entry of index.races) {
    const race = load(entry.slug);
    if (!race.winner) continue;
    const r = search(race);
    const best = Math.min(r.oneStop?.time ?? Infinity, r.twoStop?.time ?? Infinity);
    const gap = planTime(race, race.winner.plan) - best;
    assert.ok(Math.abs(gap - race.winner.gap) < 0.01, `${race.slug}: ${gap} vs ${race.winner.gap}`);
  }
});

test("lap series sums to plan time, pit loss on pit-in laps", () => {
  const plan: Plan = [["SOFT", 17], ["HARD", 20], ["SOFT", 20]];
  const laps = lapSeries(bahrain, plan);
  assert.equal(laps.length, 57);
  assert.ok(Math.abs(laps.reduce((a, b) => a + b, 0) - planTime(bahrain, plan)) < 1e-9);
  const noLoss = lapSeries(bahrain, plan, 0);
  const extra = laps.map((t, i) => t - noLoss[i]);
  assert.deepEqual(extra.flatMap((d, i) => (Math.abs(d) > 1e-9 ? [i + 1] : [])), [17, 37]);
});

test("race trace ends at average pace x laps minus race time", () => {
  const plan: Plan = [["HARD", 33], ["SOFT", 24]];
  const avg = 90;
  const trace = raceTrace(bahrain, plan, avg);
  assert.ok(Math.abs(trace[56] - (57 * avg - planTime(bahrain, plan))) < 1e-9);
});

test("legality rules", () => {
  assert.ok(isLegal(bahrain, [["SOFT", 17], ["HARD", 20], ["SOFT", 20]]));
  assert.ok(!isLegal(bahrain, [["SOFT", 28], ["SOFT", 29]]));           // one compound
  assert.ok(!isLegal(bahrain, [["SOFT", 17], ["HARD", 20]]));           // short of 57 laps
  assert.ok(!isLegal(bahrain, [["SOFT", 3], ["HARD", 54]]));            // stint under 5 laps
  assert.ok(!isLegal(bahrain, [["SOFT", 40], ["HARD", 17]]));           // Soft over its limit
  assert.ok(enumeratePlans(bahrain).every((p) => isLegal(bahrain, p)));
});

test("a higher pit loss never adds stops", () => {
  const cheap = search(bahrain, 5).ranked[0].plan.length;
  const costly = search(bahrain, 60).ranked[0].plan.length;
  assert.ok(costly <= cheap);
  assert.equal(costly, 2); // 60 s stops -> one stop
});

test("describe", () => {
  assert.equal(describe([["SOFT", 17], ["HARD", 20], ["SOFT", 20]]), "S 17 → H 20 → S 20");
});
