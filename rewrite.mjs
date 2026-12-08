// Runs every text in a JSONL file through a rewriter and appends the results.
//
//   node rewrite.mjs <in.jsonl> <out.jsonl> <engine.mjs> <label>
//
// <engine.mjs> is any ES module that exports
//
//   export async function rewrite(text) { return "rewritten text"; }
//
// The published results were made with ClaudeRewrite's engine, whose code is not
// public, so it is not included here. Plug in any rewriter (an API call, a local
// model, a person) to test it the same way. Rows from make_partial.py carry a
// `keep` part that is joined back, unchanged, in front of the rewritten rest.
//
// The run can be interrupted and restarted: finished ids are skipped.
import { readFileSync, existsSync, appendFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import path from "node:path";

const [inPath, outPath, enginePath, label] = process.argv.slice(2);
if (!inPath || !outPath || !enginePath || !label) {
  throw new Error("usage: node rewrite.mjs <in.jsonl> <out.jsonl> <engine.mjs> <label>");
}

const { rewrite } = await import(pathToFileURL(path.resolve(enginePath)).href);
if (typeof rewrite !== "function") throw new Error(`${enginePath} must export an async function rewrite(text)`);

const rows = readFileSync(inPath, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const done = new Set(
  existsSync(outPath) ? readFileSync(outPath, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).id) : [],
);
const todo = rows.filter((r) => !done.has(r.id));
console.log(`${label}: ${todo.length} to rewrite, ${done.size} already done`);

const CONCURRENCY = 4;
let next = 0;
let failed = 0;
async function worker() {
  while (next < todo.length) {
    const row = todo[next++];
    const started = Date.now();
    try {
      const rewritten = await rewrite(row.text);
      appendFileSync(
        outPath,
        JSON.stringify({
          id: row.id,
          prompt: row.prompt,
          scheme: row.scheme,
          engine: label,
          text: row.keep ? `${row.keep}\n\n${rewritten}` : rewritten,
          seconds: Math.round((Date.now() - started) / 100) / 10,
        }) + "\n",
      );
    } catch (e) {
      failed += 1;
      console.log(`  failed ${row.id}: ${e instanceof Error ? e.message.slice(0, 120) : e}`);
    }
  }
}
await Promise.all(Array.from({ length: CONCURRENCY }, worker));
console.log(`${label}: finished, ${failed} failed`);
