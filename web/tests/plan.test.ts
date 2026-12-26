import { test } from "node:test";
import assert from "node:assert/strict";
import { addStop, movePit, pitLaps, planWarnings, removeStop, setCompound } from "../src/lib/plan.ts";
import type { Plan } from "../src/lib/types.ts";

const ver: Plan = [["SOFT", 17], ["HARD", 20], ["SOFT", 20]];
const total = (p: Plan) => p.reduce((n, [, l]) => n + l, 0);
const limits = { SOFT: 26, MEDIUM: 41, HARD: 54 };

test("pit laps", () => {
  assert.deepEqual(pitLaps(ver), [17, 37]);
  assert.deepEqual(pitLaps([["HARD", 57]]), []);
});

test("moving a pit stop keeps the race length and both stints legal", () => {
  const moved = movePit(ver, 0, 25, 5);
  assert.deepEqual(moved, [["SOFT", 25], ["HARD", 12], ["SOFT", 20]]);
  assert.equal(total(moved), 57);
  assert.deepEqual(movePit(ver, 0, 50, 5)[1], ["HARD", 5]); // clamped: next stint keeps 5 laps
  assert.deepEqual(movePit(ver, 0, -3, 5)[0], ["SOFT", 5]); // clamped: first stint keeps 5 laps
  assert.deepEqual(movePit(ver, 1, 40.6, 5), [["SOFT", 17], ["HARD", 24], ["SOFT", 16]]); // rounds
  assert.equal(movePit(ver, 2, 40, 5), ver); // no such stop
});

test("set compound", () => {
  assert.deepEqual(setCompound(ver, 1, "MEDIUM"), [["SOFT", 17], ["MEDIUM", 20], ["SOFT", 20]]);
  assert.deepEqual(ver[1], ["HARD", 20]); // input not changed
});

test("add and remove stops", () => {
  const added = addStop([["SOFT", 18], ["HARD", 39]], 5);
  assert.deepEqual(added, [["SOFT", 18], ["HARD", 20], ["MEDIUM", 19]]);
  assert.equal(total(added), 57);
  assert.deepEqual(removeStop(added), [["SOFT", 18], ["HARD", 39]]);
  assert.deepEqual(removeStop([["SOFT", 18], ["HARD", 39]]), [["SOFT", 18], ["HARD", 39]]); // keeps 1 stop
  const three: Plan = [["SOFT", 15], ["HARD", 14], ["MEDIUM", 14], ["SOFT", 14]];
  assert.equal(addStop(three, 5), three); // max 3 stops
  assert.deepEqual(addStop([["SOFT", 6], ["HARD", 6]], 5), [["SOFT", 6], ["HARD", 6]]); // too short to split
});

test("warnings", () => {
  assert.deepEqual(planWarnings(ver, limits), []);
  assert.equal(planWarnings([["SOFT", 28], ["SOFT", 29]], limits).length, 3); // one compound + 2 long Softs
  assert.match(planWarnings([["SOFT", 40], ["HARD", 17]], limits)[0], /40-lap Soft/);
});
