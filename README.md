# second-read-engine

The semantic engine behind the [Second Read](https://github.com/israerusan) Obsidian
add-ons. It is a small program that turns text into vectors and finds the nearest ones.

**It runs entirely on your computer. It opens no network connections, and it contains no
code that could.** See [No network. At all.](#no-network-at-all) below — that section is
the point of this README, and it is checkable rather than merely promised.

It is not an Obsidian plugin and it is useless on its own. The plugins spawn it, talk to
it over a pipe, and kill it when they unload.

---

## What it actually does

The plugins split your notes into chunks and send them here. This program:

1. **Embeds** each chunk with a bundled [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
   ONNX model (Apache-2.0, int8-quantized, 384 dimensions, ~22 MB) — no PyTorch, no
   `transformers`, no downloads.
2. **Stores** the vectors in a SQLite database plus one flat `float32` file, in a
   per-user application-data directory — **never inside your vault**.
3. **Answers queries**: given some text, return the chunks nearest to it in meaning.

That is the whole program. It does not read your vault (it only sees the text the plugin
hands it), it does not watch your filesystem, and it has no idea what a note is beyond
the path string used as a label.

### Where it puts things

| | |
|---|---|
| Windows | `%LOCALAPPDATA%\second-read-engine\` |
| macOS | `~/Library/Application Support/second-read-engine/` |
| Linux | `${XDG_DATA_HOME:-~/.local/share}/second-read-engine/` |

```
index/<vaultKey>/chunks.sqlite3   metadata: paths, chunk ids, headings, previews
index/<vaultKey>/vectors.f32      raw little-endian float32, row-major, L2-normalized
```

Not in the vault, for three reasons: Obsidian Sync / Dropbox / iCloud replicate
`.obsidian/plugins/**` and would push a 100 MB index to your phone; "a note-taking app
wrote an executable into a documents folder and ran it" is the exact pattern that gets
software escalated by corporate endpoint security; and five plugins share one engine, so
parking it under any one plugin's folder would make the other four depend on it.

Delete the directory and everything the engine knows is gone. It can be rebuilt from your
notes at any time — it is a cache, not a source of truth.

---

## No network. At all.

The engine never makes a network request, and this is not a promise you have to take on
trust:

* **There is no network code.** No `requests`, no `httpx`, no `urllib`, no `socket` call
  anywhere in `src/`. Grep it.
* **It does not listen on a port.** It speaks over its own stdin and stdout — a pipe to
  the process that started it. There is no server, no port, no loopback listener. Nothing
  else on your machine can connect to it, because there is nothing to connect *to*. (This
  also means no firewall prompt, and no bearer token to get wrong. A loopback HTTP server
  would be authenticated by nothing: any local process — or any web page, via DNS
  rebinding against `localhost` — could have read your notes out of it.)
* **The TLS stack is excluded from the build.** `sidecar.spec` drops `ssl`, `_ssl` and
  OpenSSL from the bundle. The shipped binary physically cannot open an HTTPS connection,
  even if some future dependency tried to. You can verify this yourself by listing the
  files in the release zip: there is no `libssl`, no `libcrypto`, no `_ssl`.
* **The model is baked in.** The weights are downloaded at *build* time and bundled into
  the artifact. Your first search does not phone Hugging Face. (This is also why
  [fastembed](https://github.com/qdrant/fastembed) is not used: it fetches weights from HF
  on first use.)

The one thing that *does* touch the network is the plugin, once, when it downloads this
engine from GitHub Releases — and it verifies a SHA-256 that was baked into the plugin at
build time before it runs a single byte.

---

## Talking to it

Newline-delimited JSON-RPC on stdin/stdout. One JSON object per line, UTF-8, `\n`-terminated.

```console
$ echo '{"id":1,"method":"embed","params":{"texts":["hello world"]}}' | ./embed-sidecar
{"id":1,"result":{"dim":384,"n":1,"vectors":"<base64 float32 LE, row-major>"}}
```

```
--stdio                 speak JSON-RPC on stdin/stdout (the only transport)
--parent-pid <pid>      exit when that process is gone
--idle-exit <seconds>   exit after this long with no request (0 disables)
--data-dir <path>       where indexes live (defaults to the app-data dir above)
```

| Method | Does |
|---|---|
| `health` | Liveness + which model loaded. The spawn handshake. |
| `open` | Bind to one vault's index. Every other index method fails with `NOT_OPEN` until it succeeds. |
| `upsert` | Store a note's chunks. Chunks whose content hash is already known are **not** re-embedded. |
| `delete` | Drop notes. |
| `rename` | Move a note. Metadata only — chunk ids are content hashes, so no vector moves. |
| `query` | N texts in, N ranked hit-lists out. The only search method. |
| `stats` | Chunk/note counts, dead rows, bytes on disk. |
| `cancel` | Kill an in-flight request. Answered on the reader thread, so it lands *during* the work it cancels. |
| `embed` | The raw primitive. Used by the CI smoke test and the settings "Test engine" button. |
| `shutdown` | Acknowledge, then exit. Requests already queued ahead of it still complete. |

Errors are `{"id":N,"error":{"code":"...","message":"..."}}` with `code` one of
`BAD_REQUEST`, `NOT_OPEN`, `MODEL_ERROR`, `IO_ERROR`, `CANCELLED`, `UNSUPPORTED`.

Progress on a long `upsert` arrives as a notification with **no `id`**:
`{"method":"progress","params":{"for":7,"done":120,"total":900}}`.

**All logging goes to stderr.** stdout carries frames and nothing else — one stray
`print()` would desynchronize the protocol permanently.

### It stops when you stop Obsidian

Three independent exits, so an orphaned process is not possible: stdin closing (which is
what makes an Obsidian *crash* safe), the `--parent-pid` watchdog, and `--idle-exit`.

---

## Chunk ids are a cross-language contract

The plugins do the chunking, in TypeScript. The engine is a dumb embed-and-store. They
meet at a 16-hex-char FNV-1a-64 id computed over normalized chunk text.

`src/sidecar/chunk.py` is a port of the plugins' `shared/engine/chunk.mjs`, and
`tests/test_chunk_parity.py` **runs the real JavaScript under node** and asserts the ids
match, over a corpus that includes CJK, Greek, Turkish dotted-I, emoji, CRLF+BOM, code
fences and math blocks. A golden fixture alone would not do: it would keep passing after
the TypeScript side changed, which is precisely the drift that matters, since it is the
plugins that chunk in production.

If the two ever disagreed, nothing would raise an error. The index would just quietly rot
— the same prose stored twice under two ids, and hits keyed to chunks the plugin does not
believe exist.

---

## Building it reproducibly

Requires Python 3.12 and (for the parity test) node.

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-build.txt

python tools/fetch_model.py win-x64              # or macos-arm64 | macos-x64 | linux-x64
python -m pytest

pyinstaller sidecar.spec --noconfirm --clean
./dist/embed-sidecar/embed-sidecar --stdio       # then paste a frame
```

`tools/fetch_model.py` pins the Hugging Face **commit SHA**, not a branch. HF repos are
mutable, and a silent re-upload that changed the embedding space would not error anywhere
— it would just make every vector in every existing index incomparable with every new one.

The build is **onedir**, zipped — not onefile. Onefile re-extracts ~100 MB to a temp
directory on *every* launch (not just the first), which costs seconds per spawn and is the
single biggest Windows antivirus false-positive heuristic: "an executable writes DLLs to
temp and runs them" is textbook dropper behaviour. UPX is disabled for the same reason.
You still download exactly one file — the zip.

Measured, `win-x64`, on a mid-range laptop:

| | |
|---|---|
| Download (zip) | **48.5 MB** |
| On disk (extracted) | **105.5 MB** |
| Spawn to `health` | **~690 ms**, warm |
| Query, 100k chunks x 384 dims | ~8 ms |

### Releasing

Tag `sidecar-vX.Y.Z`. CI builds all four targets on native runners (PyInstaller cannot
cross-compile), ad-hoc codesigns macOS **after** any post-processing — Apple Silicon
`SIGKILL`s an arm64 binary with a broken signature, and it is a kernel rule, not
Gatekeeper — round-trips the actual zip through an unzip-and-run check, and publishes the
artifacts with a `SHA256SUMS.txt` and build provenance. The plugins then pin those hashes
with `node scripts/pin-engine.mjs sidecar-vX.Y.Z`.

---

## Design notes

Three decisions look like premature optimization and are not. All three were measured.

**One text per inference call, never a padded batch.** The model is *dynamically*
quantized: it derives its int8 activation scale from the min/max of the whole activation
tensor at run time — including the padding. So a long text in a batch shifts the
quantization of every short text beside it. The same string embedded alone versus next to a
long neighbour came out at **cosine 0.980**, not 1.0: a chunk's stored vector would depend
on which other chunks happened to be indexed with it, and nothing anywhere would error. The
attention mask does not save you — it correctly zeroes the *attention*, but quantization
happens before attention gets a say. Running each text alone removes the padding entirely,
and is also **2.2x faster** (125 vs 57 chunks/s), because padding every row out to the
longest member of its batch wastes more compute than batching recovers.

**Brute-force vector search, no ANN index.** `M @ q` plus `argpartition` measures 0.24 ms
at 10k chunks, 4.3 ms at 50k, 8.2 ms at 100k — all far under a 16 ms UI frame. An ANN index
would add build time, staleness on every edit, and recall loss, to speed up something
already ~100x faster than the human reading the results. Vaults do not reach the ~1M chunks
where that trade flips.

**No sqlite-vec.** python.org and `actions/setup-python` macOS builds are compiled *without*
loadable SQLite extensions, so `sqlite3.Connection` has no `enable_load_extension` attribute
at all — and PyInstaller freezes that `_sqlite3` into the app. A macOS build made the normal
way physically could not load `vec0.dylib`. It is brute-force under the hood anyway, without
a BLAS-tuned GEMM.

Also deliberately absent: **torch** (2 GB), **transformers** (a PyInstaller hidden-import
swamp), **fastapi/uvicorn/pydantic** (~15-20 MB and an unauthenticated local port), and
**int8-quantized stored vectors** (measured *slower* in numpy — it has no int8 GEMM and
upcasts to int16, falling off the BLAS path).

---

## License

MIT — see [LICENSE](LICENSE), which also lists the licenses of the bundled model weights
and runtime (all Apache-2.0, MIT, BSD or PSF).
