// Run with: node --test tests/
import assert from "node:assert/strict";
import { test } from "node:test";
import { firstCount, ranked } from "../static/rank.js";

test("the first 10% are framed, and never fewer than 3", () => {
  assert.deepEqual([0, 1, 3, 9, 30, 31, 50].map(firstCount), [0, 1, 3, 3, 3, 4, 5]);
});

test("highest score first, unscored photos after in the order added", () => {
  const photos = [
    { name: "waiting", state: "waiting" },
    { name: "low", state: "scored", score: 0.02 },
    { name: "failed", state: "failed" },
    { name: "high", state: "scored", score: 0.9 },
  ];
  assert.deepEqual(ranked(photos).map((photo) => photo.name), ["high", "low", "waiting", "failed"]);
});
