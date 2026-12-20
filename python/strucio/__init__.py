"""strucio: high-performance chemical structure parser, async exporter, and wire codec."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ._strucio import (
    AsyncWriter,
    CancelToken,
    ExportJob,
    Frame,
    FrameBatch,
    Reader,
    StrucioCancelledError,
    StrucioError,
    StrucioIoError,
    StrucioParseError,
    StrucioUnsupportedError,
    decode_cwb1,
    decode_cws_stream,
    detect_format,
    encode_cws_chunk,
    encode_cws_done,
    encode_cws_error,
    encode_cws_header,
    export_async,
    open,
    version,
)
from .ase_bridge import from_atoms, to_atoms

__version__ = version()


def read(
    path: str | Path,
    index: int | str = -1,
    *,
    fallback_ase: bool = False,
) -> Frame | list[Frame] | Any:
    """Read one frame or slice from `path`.

    When `fallback_ase=True` and the format is unsupported in Rust (e.g. legacy pickle
    `.traj`), delegates to `ase.io.read`.
    """
    p = str(path)
    try:
        reader = open(p)
    except StrucioUnsupportedError:
        if not fallback_ase:
            raise
        from ase.io import read as ase_read

        return ase_read(p, index=index)

    if isinstance(index, int):
        return reader.read_frame(index)
    if index in (":", "all"):
        return [reader.read_frame(i) for i in range(len(reader))]
    raise ValueError(f"unsupported index specification {index!r}; use int, ':', or 'all'")


def write(
    path: str | Path,
    frames: Frame | Iterable[Frame],
    *,
    format: str | None = None,
    compress: str = "none",
    zstd_level: int = 3,
    workers: int = 0,
    energy_max: float | None = None,
    fmax_max: float | None = None,
    direct: bool = False,
    atomic: bool = True,
) -> dict[str, Any]:
    """Write one or more `strucio.Frame` objects to `path` via `AsyncWriter`.

    Waits for the writer to finish and atomically commit before returning the
    export summary dictionary. Zero dependency on `numpy` or `ase`.
    """
    p = str(path)
    items = (frames,) if isinstance(frames, Frame) else frames
    with AsyncWriter(
        p,
        format=format,
        compress=compress,
        zstd_level=zstd_level,
        workers=workers,
        energy_max=energy_max,
        fmax_max=fmax_max,
        direct=direct,
        atomic=atomic,
    ) as writer:
        for frame in items:
            writer.push(frame)
        return writer.finish()


__all__ = [
    "AsyncWriter",
    "CancelToken",
    "ExportJob",
    "Frame",
    "FrameBatch",
    "Reader",
    "StrucioCancelledError",
    "StrucioError",
    "StrucioIoError",
    "StrucioParseError",
    "StrucioUnsupportedError",
    "__version__",
    "decode_cwb1",
    "decode_cws_stream",
    "detect_format",
    "encode_cws_chunk",
    "encode_cws_done",
    "encode_cws_error",
    "encode_cws_header",
    "export_async",
    "from_atoms",
    "open",
    "read",
    "to_atoms",
    "version",
    "write",
]
