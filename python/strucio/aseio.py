"""ASE-compatible I/O layer backed by Rust `strucio` with optional ASE fallback.

Drop-in replacement for `ase.io`:

    from strucio.aseio import read, iread, write

While top-level `strucio.read` / `strucio.write` stay in the zero-dependency
`strucio.Frame` world, `strucio.aseio` mirrors `ase.io` semantics (returning
`ase.Atoms` / `list[ase.Atoms]` by default, supporting ASE slice and `@index`
syntax, and transparently delegating unsupported cases to `ase.io` when
`fallback_ase=True`).
"""

from __future__ import annotations

import itertools
import os
import warnings
from collections.abc import Iterable, Iterator, Sequence
from typing import IO, TYPE_CHECKING, Any

from ._strucio import (
    AsyncWriter,
    Frame,
    StrucioUnsupportedError,
    detect_format,
    open as _rust_open,
)
from .ase_bridge import from_atoms, to_atoms

if TYPE_CHECKING:
    from ase import Atoms

# Normalized ASE / common alias -> canonical `strucio.detect_format()` name.
_FORMAT_ALIASES: dict[str, str] = {
    "xyz": "xyz",
    "extxyz": "extxyz",
    "ext-xyz": "extxyz",
    "poscar": "poscar",
    "contcar": "poscar",
    "vasp": "poscar",
    "traj": "ase-traj",
    "ase-traj": "ase-traj",
    "ase_traj": "ase-traj",
    "ulm": "ase-traj",
    "xsd": "xsd",
    "xtd": "xsd",
    "db": "ase-db",
    "ase-db": "ase-db",
    "ase_db": "ase-db",
    "sqlite": "ase-db",
    "xdatcar": "xdatcar",
    "vasp-xdatcar": "xdatcar",
    "outcar": "outcar",
    "vasp-out": "outcar",
    "cif": "cif",
    "lammps-dump": "lammps-dump",
    "lammps-dump-text": "lammps-dump",
    "dump": "lammps-dump",
    "lammps-data": "lammps-data",
    "lammps": "lammps-data",
    "cube": "cube",
    "cub": "cube",
    "chgcar": "chgcar",
    "locpot": "chgcar",
    "elfcar": "chgcar",
    "vasp-xml": "vasp-xml",
    "vasprun-xml": "vasp-xml",
    "vasprun": "vasprun-xml",
    "dmol-arc": "dmol-arc",
    "arc": "dmol-arc",
    "pdb": "pdb",
    "proteindatabank": "pdb",
    "xsf": "xsf",
}

_RUST_WRITABLE_FORMATS = frozenset({"xyz", "extxyz", "poscar", "ase-traj", "xsd"})
_SINGLE_FRAME_WRITE_FORMATS = frozenset({"poscar", "xsd"})
_COMPRESSED_SUFFIXES = (".gz", ".bz2", ".xz", ".zst", ".zstd")


def _normalize_format(fmt: str) -> str | None:
    key = fmt.strip().lower().replace("_", "-")
    if key == "vasp-xml":
        return "vasprun-xml"
    return _FORMAT_ALIASES.get(key)


def _formats_compatible_for_read(requested: str, detected: str) -> bool:
    if requested == detected:
        return True
    # ASE treats xyz and extxyz interchangeably for reading plain/extended xyz files.
    return {requested, detected} <= {"xyz", "extxyz"}


def _string2index(stridx: str) -> int | slice | str:
    """Mirror `ase.io.formats.string2index`."""
    if stridx == "all":
        return slice(None)
    if ":" not in stridx:
        try:
            return int(stridx)
        except ValueError:
            return stridx
    parts = [None if s == "" else int(s) for s in stridx.split(":")]
    if len(parts) > 3:
        raise ValueError(f"invalid slice specification {stridx!r}")
    return slice(*parts)


def _parse_filename(
    filename: str | os.PathLike[str] | IO[Any],
    index: Any | None = None,
    do_not_split_by_at_sign: bool = False,
) -> tuple[Any, Any]:
    """Mirror `ase.io.formats.parse_filename`."""
    if not isinstance(filename, str):
        return filename, index

    basename = os.path.basename(filename)
    if do_not_split_by_at_sign or "@" not in basename:
        return filename, index

    newfilename, raw_index = filename.rsplit("@", 1)
    if isinstance(index, slice):
        return newfilename, index

    try:
        newindex = _string2index(raw_index)
    except ValueError:
        warnings.warn(
            f'Can not parse index for path\n "{filename}"\n'
            "Consider setting do_not_split_by_at_sign=True if there is no index.",
            stacklevel=3,
        )
        newindex = raw_index
    return newfilename, newindex


def _resolve_index(index: Any, *, default_all: bool) -> tuple[str, int | slice | str]:
    """Return `("single", int)`, `("slice", slice)`, or `("unsupported", str)`."""
    if index is None:
        return ("slice", slice(None)) if default_all else ("single", -1)
    if isinstance(index, int):
        return ("single", int(index))
    if isinstance(index, slice):
        return ("slice", index)
    if isinstance(index, str):
        parsed = _string2index(index)
        if isinstance(parsed, int):
            return ("single", parsed)
        if isinstance(parsed, slice):
            return ("slice", parsed)
        return ("unsupported", parsed)
    raise TypeError(f"unsupported index specification {index!r}")


def _is_pathlike(obj: Any) -> bool:
    return isinstance(obj, (str, os.PathLike))


def _has_compressed_suffix(path: str) -> bool:
    return path.lower().endswith(_COMPRESSED_SUFFIXES)


def _fallback_read(
    filename: Any,
    index: Any,
    format: str | None,
    parallel: bool,
    do_not_split_by_at_sign: bool,
    as_frame: bool,
    fallback_ase: bool,
    reason: str,
    kwargs: dict[str, Any],
) -> Any:
    if not fallback_ase:
        raise StrucioUnsupportedError(reason)
    from ase.io import read as ase_read

    result = ase_read(
        filename,
        index=index,
        format=format,
        parallel=parallel,
        do_not_split_by_at_sign=do_not_split_by_at_sign,
        **kwargs,
    )
    if not as_frame:
        return result
    if isinstance(result, list):
        return [from_atoms(a) for a in result]
    return from_atoms(result)


def _fallback_iread(
    filename: Any,
    index: Any,
    format: str | None,
    parallel: bool,
    do_not_split_by_at_sign: bool,
    as_frame: bool,
    fallback_ase: bool,
    reason: str,
    kwargs: dict[str, Any],
) -> Iterator[Any]:
    if not fallback_ase:
        raise StrucioUnsupportedError(reason)
    from ase.io import iread as ase_iread

    for atoms in ase_iread(
        filename,
        index=index,
        format=format,
        parallel=parallel,
        do_not_split_by_at_sign=do_not_split_by_at_sign,
        **kwargs,
    ):
        yield from_atoms(atoms) if as_frame else atoms


def _try_open_rust_reader(
    path_str: str,
    format: str | None,
    kwargs: dict[str, Any],
) -> tuple[Any | None, str | None]:
    """Return `(reader, None)` on Rust fast path or `(None, reason)` to fall back."""
    if kwargs:
        keys = ", ".join(sorted(kwargs))
        return None, f"unsupported keyword argument(s) for Rust reader: {keys}"

    if _has_compressed_suffix(path_str):
        return None, f"compressed input suffix is not supported by Rust reader: {path_str}"

    detected = detect_format(path_str)
    if format is not None:
        canonical = _normalize_format(format)
        if canonical is None:
            return None, f"unsupported format '{format}' in Rust reader"
        if detected is None or not _formats_compatible_for_read(canonical, detected):
            return None, (
                f"explicit format '{format}' cannot use Rust reader when detected "
                f"format is '{detected}'"
            )

    try:
        return _rust_open(path_str), None
    except StrucioUnsupportedError as exc:
        return None, str(exc)


def _select_indices(total: int, slc: slice) -> range:
    return range(*slc.indices(total))


def _normalize_single_index(total: int, idx: int) -> int:
    resolved = idx + total if idx < 0 else idx
    if resolved < 0 or resolved >= total:
        raise IndexError(f"frame index {idx} out of range for reader with {total} frame(s)")
    return resolved


def read(
    filename: str | os.PathLike[str] | IO[Any],
    index: int | str | slice | None = None,
    format: str | None = None,
    parallel: bool = True,
    do_not_split_by_at_sign: bool = False,
    *,
    as_frame: bool = False,
    fallback_ase: bool = True,
    **kwargs: Any,
) -> Atoms | list[Atoms] | Frame | list[Frame] | Any:
    """Read one frame or a slice from `filename`, matching `ase.io.read`.

    Returns `ase.Atoms` (or `list[ase.Atoms]` for slices) by default.
    Pass `as_frame=True` to skip `ase.Atoms` construction and return Rust `Frame`
    objects directly.
    """
    orig_filename, orig_index = filename, index
    parsed_filename, parsed_index = _parse_filename(
        filename, index=index, do_not_split_by_at_sign=do_not_split_by_at_sign
    )

    if not _is_pathlike(parsed_filename):
        return _fallback_read(
            orig_filename,
            orig_index,
            format,
            parallel,
            do_not_split_by_at_sign,
            as_frame,
            fallback_ase,
            "non-path file objects require ase.io fallback",
            kwargs,
        )

    kind, resolved = _resolve_index(parsed_index, default_all=False)
    if kind == "unsupported":
        return _fallback_read(
            orig_filename,
            orig_index,
            format,
            parallel,
            do_not_split_by_at_sign,
            as_frame,
            fallback_ase,
            f"index selector {resolved!r} requires ase.io fallback",
            kwargs,
        )

    path_str = os.fspath(parsed_filename)
    reader, reason = _try_open_rust_reader(path_str, format, kwargs)
    if reader is None:
        return _fallback_read(
            orig_filename,
            orig_index,
            format,
            parallel,
            do_not_split_by_at_sign,
            as_frame,
            fallback_ase,
            reason or "unsupported format in Rust reader",
            kwargs,
        )

    total = len(reader)
    if kind == "single":
        idx = _normalize_single_index(total, resolved)  # type: ignore[arg-type]
        frame = reader.read_frame(idx)
        return frame if as_frame else to_atoms(frame)

    indices = _select_indices(total, resolved)  # type: ignore[arg-type]
    if as_frame:
        return [reader.read_frame(i) for i in indices]
    return [to_atoms(reader.read_frame(i)) for i in indices]


def iread(
    filename: str | os.PathLike[str] | IO[Any],
    index: int | str | slice | None = None,
    format: str | None = None,
    parallel: bool = True,
    do_not_split_by_at_sign: bool = False,
    *,
    as_frame: bool = False,
    fallback_ase: bool = True,
    **kwargs: Any,
) -> Iterator[Atoms | Frame | Any]:
    """Lazily iterate over frames from `filename`, matching `ase.io.iread`.

    Defaults to yielding all frames (`index=None` behaves like `":"`).
    Pass `as_frame=True` to yield Rust `Frame` objects directly.
    """
    orig_filename, orig_index = filename, index
    parsed_filename, parsed_index = _parse_filename(
        filename, index=index, do_not_split_by_at_sign=do_not_split_by_at_sign
    )

    if not _is_pathlike(parsed_filename):
        yield from _fallback_iread(
            orig_filename,
            orig_index,
            format,
            parallel,
            do_not_split_by_at_sign,
            as_frame,
            fallback_ase,
            "non-path file objects require ase.io fallback",
            kwargs,
        )
        return

    kind, resolved = _resolve_index(parsed_index, default_all=True)
    if kind == "unsupported":
        yield from _fallback_iread(
            orig_filename,
            orig_index,
            format,
            parallel,
            do_not_split_by_at_sign,
            as_frame,
            fallback_ase,
            f"index selector {resolved!r} requires ase.io fallback",
            kwargs,
        )
        return

    path_str = os.fspath(parsed_filename)
    reader, reason = _try_open_rust_reader(path_str, format, kwargs)
    if reader is None:
        yield from _fallback_iread(
            orig_filename,
            orig_index,
            format,
            parallel,
            do_not_split_by_at_sign,
            as_frame,
            fallback_ase,
            reason or "unsupported format in Rust reader",
            kwargs,
        )
        return

    total = len(reader)
    if kind == "single":
        idx = _normalize_single_index(total, resolved)  # type: ignore[arg-type]
        frame = reader.read_frame(idx)
        yield frame if as_frame else to_atoms(frame)
        return

    for i in _select_indices(total, resolved):  # type: ignore[arg-type]
        frame = reader.read_frame(i)
        yield frame if as_frame else to_atoms(frame)


def _has_unsupported_constraints(item: Any) -> bool:
    constraints = getattr(item, "constraints", None)
    if not constraints:
        return False
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    return any(not isinstance(c, (FixAtoms, FixCartesian, FixScaled)) for c in constraints)


def _is_single_structure(images: Any) -> bool:
    # `ase.Atoms` is iterable (yields `Atom`), so check structure types before iterating.
    if isinstance(images, Frame):
        return True
    return hasattr(images, "get_positions") and hasattr(images, "get_atomic_numbers")


def _to_frame(item: Any) -> Frame:
    if isinstance(item, Frame):
        return item
    return from_atoms(item)


def _abort_writer(writer: AsyncWriter) -> None:
    """Cancel and join `AsyncWriter` background threads without raising on cancel."""
    writer.cancel()
    # Passing a non-None exc_type selects PyAsyncWriter::__exit__'s cancel-and-join branch.
    writer.__exit__(RuntimeError, None, None)


def _write_fallback(
    filename: Any,
    images: Any,
    format: str | None,
    parallel: bool,
    append: bool,
    direct: bool,
    fallback_ase: bool,
    reason: str,
    kwargs: dict[str, Any],
) -> None:
    if not fallback_ase:
        raise StrucioUnsupportedError(reason)
    from ase.io import write as ase_write

    fb_kwargs = dict(kwargs)
    if direct and "direct" not in fb_kwargs:
        fb_kwargs["direct"] = True
    ase_write(filename, images, format=format, parallel=parallel, append=append, **fb_kwargs)


def write(
    filename: str | os.PathLike[str] | IO[Any],
    images: Atoms | Frame | Iterable[Atoms | Frame],
    format: str | None = None,
    parallel: bool = True,
    append: bool = False,
    *,
    direct: bool = False,
    atomic: bool = True,
    compress: str = "none",
    zstd_level: int = 3,
    workers: int = 0,
    fallback_ase: bool = True,
    **kwargs: Any,
) -> None:
    """Write one or more structures to `filename`, matching `ase.io.write`.

    Uses `strucio.AsyncWriter` under the hood for supported formats (`extxyz`,
    `xyz`, `poscar`/`vasp`, `traj`, `xsd`) and waits for completion before
    returning so the output is atomically on disk when `write()` returns.

    When `fallback_ase=True` (default), unsupported formats, `append=True`,
    file streams, compressed suffixes (`.gz`/`.bz2`/`.xz`/`.zst`), extra
    format kwargs, or unsupported ASE constraints delegate to `ase.io.write`.
    """
    if compress != "none":
        if not _is_pathlike(filename):
            raise StrucioUnsupportedError("compress= requires a filesystem path")
        if append:
            raise StrucioUnsupportedError("compress= cannot be combined with append=True")

    rust_fallback_reason: str | None = None
    canonical_fmt: str | None = None
    path_str: str | None = None

    if not _is_pathlike(filename):
        rust_fallback_reason = "non-path file objects require ase.io fallback"
    elif append:
        rust_fallback_reason = "append=True requires ase.io fallback"
    elif kwargs:
        keys = ", ".join(sorted(kwargs))
        rust_fallback_reason = f"unsupported keyword argument(s) for Rust writer: {keys}"
    else:
        path_str = os.fspath(filename)
        if _has_compressed_suffix(path_str):
            rust_fallback_reason = (
                f"compressed output suffix is not supported by Rust writer: {path_str}"
            )
        else:
            if format is not None:
                canonical_fmt = _normalize_format(format)
            else:
                canonical_fmt = detect_format(path_str)

            if canonical_fmt not in _RUST_WRITABLE_FORMATS:
                target = format if format is not None else path_str
                rust_fallback_reason = f"format '{target}' is not writable by Rust backend"
            elif canonical_fmt == "ase-traj" and compress != "none":
                raise StrucioUnsupportedError("compress= is not supported for ase-traj output")

    if rust_fallback_reason is not None:
        if compress != "none":
            raise StrucioUnsupportedError(
                f"{rust_fallback_reason}; compress={compress!r} cannot fall back to ase.io"
            )
        _write_fallback(
            filename,
            images,
            format,
            parallel,
            append,
            direct,
            fallback_ase,
            rust_fallback_reason,
            kwargs,
        )
        return

    assert path_str is not None and canonical_fmt is not None

    is_single = _is_single_structure(images)
    is_sequence = not is_single and isinstance(images, Sequence)
    items_iter: Iterator[Any] = iter((images,)) if is_single else iter(images)

    writer: AsyncWriter | None = None
    count = 0

    try:
        for item in items_iter:
            if not isinstance(item, Frame) and _has_unsupported_constraints(item):
                if writer is not None:
                    _abort_writer(writer)
                    writer = None
                if not fallback_ase:
                    raise StrucioUnsupportedError(
                        "constraint type is not supported by Rust writer; "
                        "set fallback_ase=True to delegate to ase.io.write"
                    )
                if compress != "none":
                    raise StrucioUnsupportedError(
                        "unsupported constraint cannot fall back to ase.io.write "
                        f"with compress={compress!r}"
                    )
                if is_single:
                    replay: Any = item
                elif is_sequence:
                    replay = images
                elif count == 0:
                    replay = itertools.chain((item,), items_iter)
                else:
                    raise StrucioUnsupportedError(
                        f"unsupported constraint encountered at frame {count} of a "
                        "non-rewindable iterator; pass a list/sequence to enable ASE fallback"
                    )
                _write_fallback(
                    filename,
                    replay,
                    format,
                    parallel,
                    append,
                    direct,
                    True,
                    "unsupported constraint",
                    kwargs,
                )
                return

            if canonical_fmt in _SINGLE_FRAME_WRITE_FORMATS and count >= 1:
                if writer is not None:
                    _abort_writer(writer)
                    writer = None
                raise ValueError(f"{canonical_fmt} requires exactly 1 frame, got >1")

            frame = _to_frame(item)
            if writer is None:
                writer = AsyncWriter(
                    path_str,
                    format=canonical_fmt,
                    compress=compress,
                    zstd_level=zstd_level,
                    workers=workers,
                    direct=direct,
                    atomic=atomic,
                )
                writer.__enter__()
            writer.push(frame)
            count += 1
    except BaseException:
        if writer is not None:
            _abort_writer(writer)
        raise

    if writer is None:
        # Empty iterable: let AsyncWriter produce an empty file for multi-frame
        # formats, or error cleanly for single-frame formats (poscar/xsd).
        if canonical_fmt in _SINGLE_FRAME_WRITE_FORMATS:
            raise ValueError(f"{canonical_fmt} requires exactly 1 frame, got 0")
        with AsyncWriter(
            path_str,
            format=canonical_fmt,
            compress=compress,
            zstd_level=zstd_level,
            workers=workers,
            direct=direct,
            atomic=atomic,
        ):
            pass
        return

    writer.finish()


__all__ = [
    "from_atoms",
    "iread",
    "read",
    "to_atoms",
    "write",
]
