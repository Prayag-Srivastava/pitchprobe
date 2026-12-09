import assert from "node:assert/strict";
import { test } from "node:test";
import { describeError, statusForCompletion } from "../src/outcome.js";

test("maps AI-service run health onto analysis status", () => {
  assert.equal(statusForCompletion("completed", { outcome: "ok" }), "completed");
  assert.equal(statusForCompletion("completed", { outcome: "failed" }), "failed");
  assert.equal(statusForCompletion("completed", { outcome: "degraded" }), "degraded");
  assert.equal(statusForCompletion("completed", { outcome: "rejected" }), "rejected");
  assert.equal(statusForCompletion("completed", null), "completed"); // older AI service without health
  assert.equal(statusForCompletion("invalid", { outcome: "ok" }), "invalid");
});

test("rate-limit errors get a readable explanation", () => {
  assert.match(describeError("RateLimitError: Error code: 429 - tokens per minute"), /^Rate limit reached/);
  assert.equal(describeError("ValueError: boom"), "ValueError: boom");
});
