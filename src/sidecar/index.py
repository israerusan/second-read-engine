"""The chunk index: SQLite for metadata, one memmapped float32 matrix for vectors.

Schema is DESIGN 6.3 verbatim. Two decisions in it are load-bearing and were
measured, not guessed:

**Brute force, not an ANN index.** ``M @ q`` + ``argpartition`` measures 0.24 ms at
10k x 384, 4.3 ms at 50k, 8.2 ms at 100k (p90 10.2 ms) — far under a 16 ms frame,
on the machine class this ships to. An ANN index would add build time, staleness on
every edit, and recall loss, to optimize something already ~100x faster than the
human reading the results. Vaults do not reach the ~1M chunks where that trade flips.

**No sqlite-vec.** python.org and ``actions/setup-python`` macOS builds are compiled
without ``--enable-loadable-sqlite-extensions``, so ``sqlite3.Connection`` has no
``enable_load_extension`` attribute at all — and PyInstaller freezes *that* ``_sqlite3``
into the app. The shipped macOS sidecar physically could not load ``vec0.dylib``.
``vec0`` is brute force anyway, without a BLAS-tuned GEMM.

**No int8 quantization of stored vectors.** Measured *slower* in numpy (37 ms vs
5.7 ms at 100k x 256): numpy has no int8 GEMM and upcasts to int16, falling off the
BLAS path entirely.

Vectors are L2-normalized at write time, so cosine similarity == dot product and the
whole search is one matmul.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .jsonrpc import IO_ERROR, UNSUPPORTED, RpcError

SCHEMA_VERSION = 1

#: Rewrite the vector file when this fraction of its rows is dead.
COMPACT_DEAD_RATIO = 0.30

#: Grow the vector file in blocks — one ``truncate`` + ``memmap`` reopen per block, not per row.
GROW_BLOCK_ROWS = 1024

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);

CREATE TABLE IF NOT EXISTS chunks (
  row     INTEGER PRIMARY KEY,
  ns      TEXT    NOT NULL,
  key     TEXT    NOT NULL,
  note    TEXT    NOT NULL,
  ord     INTEGER NOT NULL,
  mtime   INTEGER NOT NULL,
  heading TEXT    NOT NULL DEFAULT '',
  preview TEXT    NOT NULL,
  dead    INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS chunks_ident ON chunks(ns, note, ord) WHERE dead = 0;
CREATE INDEX IF NOT EXISTS chunks_note ON chunks(ns, note);
CREATE INDEX IF NOT EXISTS chunks_key  ON chunks(ns, key);

CREATE TABLE IF NOT EXISTS notes (
  ns TEXT, note TEXT, mtime INTEGER, nchunks INTEGER, PRIMARY KEY (ns, note)
);

CREATE TABLE IF NOT EXISTS freelist (row INTEGER PRIMARY KEY);
"""

#: The UI shows this much of a hit. DESIGN 6.3: "first 160 chars".
PREVIEW_CHARS = 160


def preview_of(text: str) -> str:
    flat = " ".join(str(text).split())
    return flat[:PREVIEW_CHARS]


class IndexIOError(RpcError):
    def __init__(self, message: str) -> None:
        super().__init__(IO_ERROR, message)


class ChunkIndex:
    """One vault's index. Exactly one is open per process (the broker guarantees it)."""

    def __init__(self, directory: Path, dim: int, engine: str, model: str) -> None:
        self.dir = Path(directory)
        self.dim = int(dim)
        self.engine = engine
        self.model = model
        self.created = not (self.dir / "chunks.sqlite3").exists()

        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise IndexIOError(f"Cannot create the index directory {self.dir}: {exc}") from exc

        self.db_path = self.dir / "chunks.sqlite3"
        self.vec_path = self.dir / "vectors.f32"

        self.db = sqlite3.connect(str(self.db_path), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

        self._check_or_write_meta()

        self._rows = int(self._meta_int("rows", 0))
        self._mm: np.memmap | None = None
        self._capacity = 0
        self._open_vectors()

    # ------------------------------------------------------------------ meta

    def _meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT v FROM meta WHERE k = ?", (key,)).fetchone()
        return None if row is None else str(row["v"])

    def _meta_int(self, key: str, default: int) -> int:
        value = self._meta(key)
        try:
            return int(value) if value is not None else default
        except ValueError:
            return default

    def _set_meta(self, key: str, value: Any) -> None:
        self.db.execute(
            "INSERT INTO meta (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            (key, str(value)),
        )

    def _check_or_write_meta(self) -> None:
        """Refuse to reuse an index built by a different model.

        A potion vector and a MiniLM vector are not comparable — a 256-dim index read
        as 384-dim would not even error, it would just return garbage neighbours
        forever. So a mismatch is UNSUPPORTED and the client rebuilds (DESIGN 6.5).
        """
        existing = self._meta("schema_version")
        if existing is None:
            self._set_meta("schema_version", SCHEMA_VERSION)
            self._set_meta("dim", self.dim)
            self._set_meta("model", self.model)
            self._set_meta("engine", self.engine)
            self._set_meta("rows", 0)
            return

        if self._meta_int("schema_version", 0) != SCHEMA_VERSION:
            raise RpcError(
                UNSUPPORTED,
                f"This index was written by schema v{self._meta('schema_version')}, "
                f"and this engine speaks v{SCHEMA_VERSION}. Rebuild the index.",
            )
        stored_dim = self._meta_int("dim", -1)
        stored_engine = self._meta("engine")
        stored_model = self._meta("model")
        if stored_dim != self.dim or stored_engine != self.engine or stored_model != self.model:
            raise RpcError(
                UNSUPPORTED,
                f"This index holds {stored_dim}-dim {stored_model} ({stored_engine}) vectors, "
                f"and this engine produces {self.dim}-dim {self.model} ({self.engine}) vectors. "
                "They are not comparable. Rebuild the index.",
            )

    # --------------------------------------------------------------- vectors

    def _open_vectors(self) -> None:
        needed = max(self._rows, 1)
        size = needed * self.dim * 4
        try:
            if not self.vec_path.exists():
                with open(self.vec_path, "wb") as handle:
                    handle.truncate(size)
            elif self.vec_path.stat().st_size < size:
                with open(self.vec_path, "r+b") as handle:
                    handle.truncate(size)
            capacity = max(needed, self.vec_path.stat().st_size // (self.dim * 4))
            self._mm = np.memmap(
                self.vec_path, dtype=np.float32, mode="r+", shape=(capacity, self.dim)
            )
            self._capacity = capacity
        except OSError as exc:
            raise IndexIOError(f"Cannot open the vector file {self.vec_path}: {exc}") from exc

    def _ensure_capacity(self, rows: int) -> None:
        if rows <= self._capacity:
            return
        target = max(rows, self._capacity * 2, GROW_BLOCK_ROWS)
        self.flush()
        self._mm = None  # release the mapping before truncating; Windows will not resize a mapped file
        with open(self.vec_path, "r+b") as handle:
            handle.truncate(target * self.dim * 4)
        self._mm = np.memmap(self.vec_path, dtype=np.float32, mode="r+", shape=(target, self.dim))
        self._capacity = target

    def _write_vector(self, row: int, vector: np.ndarray) -> None:
        self._ensure_capacity(row + 1)
        assert self._mm is not None
        self._mm[row] = vector

    def flush(self) -> None:
        if self._mm is not None:
            self._mm.flush()

    # ------------------------------------------------------------ allocation

    def _alloc_row(self) -> int:
        """A free row: the freelist first, then the high-water mark."""
        row = self.db.execute("SELECT row FROM freelist ORDER BY row LIMIT 1").fetchone()
        if row is not None:
            reused = int(row["row"])
            self.db.execute("DELETE FROM freelist WHERE row = ?", (reused,))
            # The dead chunk still occupies this PRIMARY KEY. It must go before the
            # new one can take the id.
            self.db.execute("DELETE FROM chunks WHERE row = ?", (reused,))
            return reused

        new_row = self._rows
        self._rows += 1
        self._set_meta("rows", self._rows)
        self._ensure_capacity(self._rows)
        return new_row

    def _free_rows(self, rows: Iterable[int]) -> None:
        rows = list(rows)
        if not rows:
            return
        self.db.executemany("UPDATE chunks SET dead = 1 WHERE row = ?", [(r,) for r in rows])
        self.db.executemany("INSERT OR IGNORE INTO freelist (row) VALUES (?)", [(r,) for r in rows])

    # --------------------------------------------------------------- queries

    def counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for row in self.db.execute(
            "SELECT ns, COUNT(*) AS chunks, COUNT(DISTINCT note) AS notes "
            "FROM chunks WHERE dead = 0 GROUP BY ns"
        ):
            out[str(row["ns"])] = {"chunks": int(row["chunks"]), "notes": int(row["notes"])}
        return out

    def total_chunks(self) -> int:
        row = self.db.execute("SELECT COUNT(*) AS n FROM chunks WHERE dead = 0").fetchone()
        return int(row["n"])

    def total_notes(self) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM (SELECT DISTINCT ns, note FROM chunks WHERE dead = 0)"
        ).fetchone()
        return int(row["n"])

    def dead_rows(self) -> int:
        row = self.db.execute("SELECT COUNT(*) AS n FROM freelist").fetchone()
        return int(row["n"])

    def bytes_on_disk(self) -> int:
        total = 0
        for path in (self.db_path, self.vec_path):
            try:
                total += path.stat().st_size
            except OSError:
                pass
        for suffix in ("-wal", "-shm"):
            try:
                total += Path(str(self.db_path) + suffix).stat().st_size
            except OSError:
                pass
        return total

    # ---------------------------------------------------------------- upsert

    def upsert(
        self,
        ns: str,
        note: str,
        mtime: int,
        chunks: Sequence[dict[str, Any]],
        embed: Callable[[Sequence[str]], np.ndarray],
        should_cancel: Callable[[], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        batch_size: int = 32,
    ) -> dict[str, int]:
        """Store a note's chunks. Returns ``{embedded, skipped, removed}``.

        A chunk whose ``key`` we already hold — at this ord, or anywhere else in the
        namespace — is NOT re-embedded: its vector is reused. That is the whole point
        of content-hashed chunk ids. Editing one paragraph of a 40-chunk note embeds
        one chunk, not forty, and moving a note embeds nothing at all.
        """
        existing = {
            int(r["ord"]): (int(r["row"]), str(r["key"]))
            for r in self.db.execute(
                "SELECT row, ord, key FROM chunks WHERE ns = ? AND note = ? AND dead = 0",
                (ns, note),
            )
        }

        incoming_ords = {int(c["ord"]) for c in chunks}
        stale = [row for ord_, (row, _key) in existing.items() if ord_ not in incoming_ords]

        embedded = 0
        skipped = 0

        # Two passes: decide everything first, then embed. The plan must be fixed before
        # any row is allocated, because a donor lookup reads a vector at a row that a
        # later allocation could otherwise have already recycled out from under it.
        plan: list[tuple[int, dict[str, Any], np.ndarray | None]] = []
        for chunk in chunks:
            ord_ = int(chunk["ord"])
            key = str(chunk["key"])
            prior = existing.get(ord_)

            if prior is not None and prior[1] == key:
                # Same content at the same position: metadata refresh only.
                self.db.execute(
                    "UPDATE chunks SET mtime = ?, heading = ?, preview = ? WHERE row = ?",
                    (int(mtime), str(chunk.get("heading", "")), preview_of(chunk.get("text", "")), prior[0]),
                )
                skipped += 1
                continue

            row = prior[0] if prior is not None else None
            donor = self.db.execute(
                "SELECT row FROM chunks WHERE ns = ? AND key = ? AND dead = 0 LIMIT 1", (ns, key)
            ).fetchone()

            vector: np.ndarray | None = None
            if donor is not None:
                assert self._mm is not None
                vector = np.array(self._mm[int(donor["row"])], dtype=np.float32, copy=True)
                skipped += 1
            else:
                embedded += 1

            plan.append((row if row is not None else -1, chunk, vector))

        # Rows are allocated only now, after the plan is fixed: allocating inside the
        # loop above could hand a freelist row to one chunk while a donor lookup was
        # still reading the vector at that row.
        to_embed: list[tuple[int, dict[str, Any]]] = []
        materialized: list[tuple[int, dict[str, Any], np.ndarray | None]] = []
        for row, chunk, vector in plan:
            actual = row if row >= 0 else self._alloc_row()
            materialized.append((actual, chunk, vector))
            if vector is None:
                to_embed.append((actual, chunk))

        total = len(to_embed)
        vectors: dict[int, np.ndarray] = {}
        for start in range(0, total, batch_size):
            if should_cancel is not None:
                should_cancel()
            batch = to_embed[start : start + batch_size]
            matrix = embed([str(c.get("text", "")) for _row, c in batch])
            for offset, (row, _chunk) in enumerate(batch):
                vectors[row] = matrix[offset]
            if on_progress is not None:
                on_progress(min(start + len(batch), total), total)
        if total == 0 and on_progress is not None:
            on_progress(0, 0)

        for row, chunk, vector in materialized:
            vec = vector if vector is not None else vectors[row]
            self._write_vector(row, vec)
            self.db.execute(
                "INSERT INTO chunks (row, ns, key, note, ord, mtime, heading, preview, dead) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0) "
                "ON CONFLICT(row) DO UPDATE SET ns = excluded.ns, key = excluded.key, "
                "note = excluded.note, ord = excluded.ord, mtime = excluded.mtime, "
                "heading = excluded.heading, preview = excluded.preview, dead = 0",
                (
                    row,
                    ns,
                    str(chunk["key"]),
                    note,
                    int(chunk["ord"]),
                    int(mtime),
                    str(chunk.get("heading", "")),
                    preview_of(chunk.get("text", "")),
                ),
            )

        self._free_rows(stale)

        if chunks:
            self.db.execute(
                "INSERT INTO notes (ns, note, mtime, nchunks) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(ns, note) DO UPDATE SET mtime = excluded.mtime, nchunks = excluded.nchunks",
                (ns, note, int(mtime), len(chunks)),
            )
        else:
            self.db.execute("DELETE FROM notes WHERE ns = ? AND note = ?", (ns, note))

        self.flush()
        self.maybe_compact()
        return {"embedded": embedded, "skipped": skipped, "removed": len(stale)}

    # ---------------------------------------------------------------- delete

    def delete(self, ns: str, notes: Sequence[str]) -> int:
        removed = 0
        for note in notes:
            rows = [
                int(r["row"])
                for r in self.db.execute(
                    "SELECT row FROM chunks WHERE ns = ? AND note = ? AND dead = 0", (ns, str(note))
                )
            ]
            self._free_rows(rows)
            self.db.execute("DELETE FROM notes WHERE ns = ? AND note = ?", (ns, str(note)))
            removed += len(rows)
        self.maybe_compact()
        return removed

    # ---------------------------------------------------------------- rename

    def rename(self, ns: str, source: str, target: str) -> int:
        """Metadata only. Chunk keys are content hashes, so no vector moves."""
        if source == target:
            row = self.db.execute(
                "SELECT COUNT(*) AS n FROM chunks WHERE ns = ? AND note = ? AND dead = 0",
                (ns, source),
            ).fetchone()
            return int(row["n"])

        # A rename onto an existing path is a replace. Its rows must be freed first or
        # the (ns, note, ord) unique index rejects the update.
        clobbered = [
            int(r["row"])
            for r in self.db.execute(
                "SELECT row FROM chunks WHERE ns = ? AND note = ? AND dead = 0", (ns, target)
            )
        ]
        self._free_rows(clobbered)
        self.db.execute("DELETE FROM notes WHERE ns = ? AND note = ?", (ns, target))

        cursor = self.db.execute(
            "UPDATE chunks SET note = ? WHERE ns = ? AND note = ? AND dead = 0", (target, ns, source)
        )
        moved = int(cursor.rowcount or 0)
        self.db.execute(
            "UPDATE notes SET note = ? WHERE ns = ? AND note = ?", (target, ns, source)
        )
        self.maybe_compact()
        return moved

    # ----------------------------------------------------------------- query

    def query(
        self,
        ns: str,
        vectors: np.ndarray,
        k: int,
        min_score: float,
        exclude: Sequence[str] = (),
        newer_than: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """N query vectors in, N ranked hit-lists out.

        The matmul runs over every allocated row and the ineligible rows are masked
        *after* it. That is deliberate: gathering the eligible rows into a contiguous
        matrix first would copy up to 154 MB at 100k x 384, which costs far more than
        the matmul it would save.
        """
        n = int(vectors.shape[0])
        if n == 0:
            return []
        if self._rows == 0 or self._mm is None:
            return [[] for _ in range(n)]

        eligible = self._eligible_rows(ns, exclude, newer_than)
        if eligible.size == 0:
            return [[] for _ in range(n)]

        matrix = np.asarray(self._mm[: self._rows])
        scores = matrix @ vectors.T.astype(np.float32)  # (rows, n)

        mask = np.zeros(self._rows, dtype=bool)
        mask[eligible] = True
        scores[~mask] = -np.inf

        results: list[list[dict[str, Any]]] = []
        take = max(1, int(k))
        for i in range(n):
            column = scores[:, i]
            count = min(take, eligible.size)
            if count <= 0:
                results.append([])
                continue
            top = np.argpartition(-column, count - 1)[:count]
            top = top[np.argsort(-column[top], kind="stable")]
            hits: list[dict[str, Any]] = []
            for row in top:
                score = float(column[row])
                if not np.isfinite(score) or score < min_score:
                    continue
                meta = self.db.execute(
                    "SELECT key, note, ord, heading, preview FROM chunks WHERE row = ?", (int(row),)
                ).fetchone()
                if meta is None:
                    continue
                hits.append(
                    {
                        "key": str(meta["key"]),
                        "note": str(meta["note"]),
                        "ord": int(meta["ord"]),
                        "score": round(score, 6),
                        "heading": str(meta["heading"]),
                        "preview": str(meta["preview"]),
                    }
                )
            results.append(hits)
        return results

    def _eligible_rows(
        self, ns: str, exclude: Sequence[str], newer_than: int | None
    ) -> np.ndarray:
        sql = "SELECT row FROM chunks WHERE ns = ? AND dead = 0"
        params: list[Any] = [ns]
        if newer_than is not None:
            sql += " AND mtime > ?"
            params.append(int(newer_than))
        excluded = [str(e) for e in exclude]
        if excluded:
            sql += f" AND note NOT IN ({','.join('?' * len(excluded))})"
            params.extend(excluded)
        rows = [int(r["row"]) for r in self.db.execute(sql, params)]
        return np.array(rows, dtype=np.int64)

    # ------------------------------------------------------------ compaction

    def maybe_compact(self) -> bool:
        if self._rows == 0:
            return False
        if self.dead_rows() / self._rows <= COMPACT_DEAD_RATIO:
            return False
        self.compact()
        return True

    def compact(self) -> None:
        """Rewrite ``vectors.f32`` and renumber ``chunks.row``, in one transaction."""
        live = [int(r["row"]) for r in self.db.execute("SELECT row FROM chunks WHERE dead = 0 ORDER BY row")]
        assert self._mm is not None

        packed = np.zeros((max(len(live), 1), self.dim), dtype=np.float32)
        for new_row, old_row in enumerate(live):
            packed[new_row] = self._mm[old_row]

        self.flush()
        self._mm = None
        tmp = self.vec_path.with_suffix(".f32.tmp")
        with open(tmp, "wb") as handle:
            handle.write(packed.tobytes())
        os.replace(tmp, self.vec_path)

        self.db.execute("BEGIN")
        try:
            self.db.execute("DELETE FROM chunks WHERE dead = 1")
            self.db.execute("DELETE FROM freelist")
            # Two passes through a negative id space. Renumbering in place would collide
            # with rows that have not been moved yet; negatives cannot collide with any
            # live row, and PRIMARY KEY on INTEGER happily holds them.
            self.db.executemany(
                "UPDATE chunks SET row = ? WHERE row = ?",
                [(-1 - new_row, old_row) for new_row, old_row in enumerate(live)],
            )
            self.db.execute("UPDATE chunks SET row = -1 - row WHERE row < 0")
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise

        self._rows = len(live)
        self._set_meta("rows", self._rows)
        self._capacity = 0
        self._open_vectors()

    # ----------------------------------------------------------------- close

    def close(self) -> None:
        self.flush()
        self._mm = None
        try:
            self.db.close()
        except sqlite3.Error:
            pass
