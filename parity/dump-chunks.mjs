/**
 * The other half of the chunk-id parity test.
 *
 * Reads a JSON array of markdown documents on stdin, runs the REAL, vendored
 * `chunk.mjs` over each, and writes the chunk ids/text/headings to stdout as JSON.
 * `tests/test_chunk_parity.py` diffs that against the Python port.
 *
 * This exists because a golden fixture alone would only prove that Python still
 * agrees with a file someone once generated — it would keep passing after the TS
 * chunker changed. Executing the actual JS is the only thing that catches drift on
 * the side that matters, since it is the plugins that chunk in production and the
 * sidecar that has to recognize what they send.
 *
 *   node parity/dump-chunks.mjs < docs.json > chunks.json
 */
import { chunkNote } from "./chunk.mjs";

const chunks = [];
process.stdin.setEncoding("utf8");
for await (const piece of process.stdin) chunks.push(piece);

const docs = JSON.parse(chunks.join(""));
const out = docs.map((markdown) =>
	chunkNote(markdown).map((c) => ({ key: c.key, ord: c.ord, text: c.text, heading: c.heading }))
);

process.stdout.write(JSON.stringify(out));
