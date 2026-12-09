import assert from "node:assert/strict";
import { test } from "node:test";
import { createSseParser } from "../src/aiClient.js";

test("parses events split across chunks", () => {
  const feed = createSseParser();
  assert.deepEqual(feed('event: a\ndata: {"type":"run_st'), []);
  assert.deepEqual(feed('arted"}\n\ndata: {"type":"x","n":1}\n\n'), [{ type: "run_started" }, { type: "x", n: 1 }]);
});

test("handles CRLF and ignores malformed frames", () => {
  const feed = createSseParser();
  assert.deepEqual(feed('data: nope\r\n\r\ndata: {"ok":true}\r\n\r\n'), [{ ok: true }]);
});
