"""The Second Read semantic engine — a local, offline, stdio JSON-RPC sidecar.

It embeds text with a bundled ONNX model, stores the vectors in a SQLite +
memmapped-float32 index, and answers nearest-neighbour queries. It opens no
sockets and makes no network requests, ever. See README.md.
"""

VERSION = "1.0.0"

__all__ = ["VERSION"]
