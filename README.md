# strucio

[![PyPI](https://img.shields.io/pypi/v/strucio)](https://pypi.org/project/strucio/)
[![crates.io](https://img.shields.io/crates/v/strucio)](https://crates.io/crates/strucio)
[![Python](https://img.shields.io/badge/CPython-3.11%2B%20(abi3)-blue)](https://pypi.org/project/strucio/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/jlcai09/strucio/blob/main/LICENSE)

Fast computational chemistry structure and trajectory I/O written in Rust, with a Python package (including an ASE-compatible `strucio.aseio` layer), a Rust crate, and a standalone CLI.

- **Fast & memory-safe**: pure Rust parsers with random frame access and bounded streaming export.
- **Lazy Python imports**: `import strucio` and `import strucio.aseio` never eagerly import `numpy` or `ase` (accessing `Frame` array properties or `reader.volume()` requires `numpy`; `strucio.aseio` requires `ase` and `numpy`).
- **ASE-compatible I/O layer**: `from strucio.aseio import read, iread, write` mirrors `ase.io` for supported workflows with conditional fallback to `ase.io`.
- **Atomic writes & optional streaming compression**: temporary-file + `sync_all` + rename commits, with optional outer `gzip` or `zstd` compression on async text exports.
- **Stable ABI wheels**: a single `cp311-abi3` wheel per target platform runs natively on CPython **3.11, 3.12, 3.13, and newer**.

---

## Requirements & Installation

- **Python**: CPython `>= 3.11` for prebuilt `abi3` wheels
- **Rust**: Rust `>= 1.88` (edition `2024`) when building from source or using the Rust crates

### Python

```bash
pip install strucio          # Core parser & exporter (no mandatory runtime deps)
pip install "strucio[ase]"   # Installs ase>=3.22 and numpy>=1.24 for strucio.aseio
```

Prebuilt PyPI wheel targets:

| Platform | Architecture | Compatibility tag |
| --- | --- | --- |
| Linux glibc | `x86_64`, `aarch64` | `manylinux2014` |
| Linux musl | `x86_64` | `musllinux_1_2` |
| macOS | Apple Silicon, Intel | `arm64`, `x86_64` |
| Windows | `x64` | `win_amd64` |

*(CI runs Rust tests on Linux, macOS, and Windows; Python `pytest` runs on Ubuntu with Python 3.12.)*

### Rust

```bash
cargo add strucio
```

| Feature | Default | Functionality |
| --- | :---: | --- |
| `async` | ✓ | `strucio::async_io`, background export, streaming compression |
| `wire` | ✓ | `strucio::wire`, `CWB1` / `CWS1` binary codecs |
| `ase-db` | ✓ | ASE SQLite database reader |

> Disabling default features on the `strucio` facade removes `async` and `wire`, while `strucio-core`'s default `ase-db` (SQLite) feature stays enabled. For a SQLite-free synchronous build, depend on `strucio-core = { version = "0.1", default-features = false }`.

### CLI

```bash
cargo install strucio-cli   # Builds from source; installs the `strucio` binary
```

---

## Quick Start

### Python — ASE-compatible I/O (`strucio.aseio`)

```python
from strucio.aseio import iread, read, write

atoms = read("md.traj")              # Last frame as ase.Atoms
subset = read("md.extxyz@0:10:2")    # Supports ASE slices and @index syntax

for frame in iread("md.extxyz"):
    ...

write("POSCAR", atoms, format="vasp", direct=True)  # Requires a valid invertible cell
```

When `fallback_ase=True` (the default), `strucio.aseio` delegates to `ase.io` on `StrucioUnsupportedError`, mismatched/unknown explicit `format=`, `append=True`, file-like streams, compressed suffixes (`.gz`/`.bz2`/`.xz`/`.zst`), extra format-specific kwargs, and unsupported constraints. Ordinary parse errors and missing files propagate directly; `parallel=` is forwarded only when falling back to ASE. Set `fallback_ase=False` to disable fallback.

### Python — Native `Frame` API

```python
import strucio

reader = strucio.open("md.traj")
print(len(reader), reader.format)

frame = strucio.read("md.traj", index=-1)     # Supports int, ":", or "all"
strucio.write("out.extxyz", (reader[i] for i in range(len(reader))))
```

General slice strings and `@index` syntax belong to `strucio.aseio`; native `strucio.read()` accepts integer indices, `":"`, or `"all"`.

### Python — Async Export & Streaming Compression

```python
import strucio

# Background file-to-file conversion with progress & cancellation
job = strucio.export_async(
    "md.traj",
    "selected.extxyz.zst",
    format="extxyz",
    select="0:100:2",
    compress="zstd",
)
print(job.progress())
summary = job.wait()
print(summary["frames_written"])
```

```python
import strucio

reader = strucio.open("md.traj")

# Incremental streaming writer with backpressure & atomic commit
with strucio.AsyncWriter("out.extxyz") as writer:
    for i in range(len(reader)):
        writer.push(reader[i])
```

Compression notes:
- Async streaming compression (`compress="gzip"` or `compress="zstd"`, default `zstd_level=3`) applies to text formats (`extxyz`, `xyz`, `poscar`, `xsd`); `ase-traj` and synchronous Rust export reject compression.
- Output paths are written verbatim — `.zst` / `.gz` is **not** appended automatically.
- Compressed input files are not read natively; decompress them first (or rely on `ase.io` fallback for `.gz`/`.bz2`/`.xz`).
- `strucio.aseio.write()` does not combine compressed filename suffixes with an explicit `compress=` argument.

### Rust

```rust
use strucio::{AnyReader, Result};

fn main() -> Result<()> {
    let reader = AnyReader::open("md.traj", None, None)?;
    println!("format={:?} frames={}", reader.format(), reader.len());
    if let Some(index) = reader.len().checked_sub(1) {
        let last = reader.read_frame(index)?;
        println!("atoms={} energy={:?}", last.n_atoms(), last.energy);
    }
    Ok(())
}
```

### CLI

```bash
strucio --help
strucio info md.traj
strucio energies md.traj --json
strucio slice md.traj sub.extxyz --frames 0:100:2
strucio convert md.extxyz out.extxyz.zst --format extxyz --compress zstd --fmax-max 0.05
```

`--fmax-max 0.05` filters in `eV/Å`, excludes completely fixed atoms, and keeps frames without force data. The CLI also provides `dump-wire` (`CWB1`/`CWS1` encoding) and flags such as `--select`, `--workers`, `--energy-max`, `--zstd-level`, and `--no-atomic`.

---

## Supported Formats

| Format | Read | Write | Notes |
| --- | :---: | :---: | --- |
| `extxyz` / `xyz` | ✓ | ✓ | Multi-frame, metadata, custom arrays (whitespace-separated lattice values) |
| `POSCAR` / `CONTCAR` (`vasp`) | ✓ | ✓ | Single-frame, requires finite invertible cell, `direct=True`, Selective Dynamics |
| ASE `.traj` (ULM v3) | ✓ | ✓ | Random access; legacy pickle `.traj` is rejected natively (`strucio.aseio` attempts ASE fallback) |
| Materials Studio `.xsd` | ✓ | ✓ | Single-frame, uniform PBC (all `True` or all `False`), `FixAtoms`, charge/spin |
| ASE `.db` (SQLite) | ✓ | — | Schema versions 1–9, enabled by default (`ase-db` feature) |
| `XDATCAR` / `OUTCAR` / `vasprun.xml` | ✓ | — | VASP trajectories & calculation outputs |
| `CIF` / `PDB` / `XSF` / DMol³ / BIOSYM `.arc` | ✓ | — | Common crystallographic & molecular formats |
| `LAMMPS` (`dump` / `data`) | ✓ | — | Auto-detects `.lammps`, `.lammpsdata`, `.lmp` (for `.data`, pass `format="lammps-data"`) |
| Gaussian `Cube` / `CHGCAR` / `LOCPOT` / `ELFCAR` | ✓ | — | Structure and first scalar grid (`reader.volume()` in Python) |

---

## Development

```bash
cargo test --workspace --locked
cargo build --release -p strucio-cli

# Inside an activated Python 3.11+ virtual environment
python -m pip install "maturin>=1.8,<2.0"
maturin develop --release --extras dev
python -m pytest tests/
```

<details>
<summary>Repository layout</summary>

- `crates/strucio` — unified Rust facade crate
- `crates/strucio-core` — synchronous parsers, writers, data model, metrics
- `crates/strucio-async` — bounded 3-stage async exporter & streaming compression
- `crates/strucio-wire` — pure-bytes binary wire codec (`CWB1`/`CWS1`)
- `crates/strucio-cli` — `strucio` CLI binary (`mimalloc` on `musl`)
- `crates/strucio-py` — PyO3 + NumPy (`abi3-py311`) extension (built via `maturin`, `publish = false`)
- `python/strucio/` — Python package (`strucio` & `strucio.aseio`)

</details>

## License

MIT — see [LICENSE](https://github.com/jlcai09/strucio/blob/main/LICENSE).
