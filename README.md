# strucio

High-performance computational chemistry structure parser, asynchronous exporter, CLI, and Python/ASE library written in Rust (`edition = 2024`, `rust-version = 1.88`, Python `abi3-py311` >= 3.11).

`strucio` focuses strictly on structure/trajectory parsing, indexing, geometry metrics, async atomic export, and pure-bytes wire serialization.

## Workspace Crates

| Crate | crates.io | Purpose |
| --- | --- | --- |
| `strucio` | yes | Unified facade crate (`cargo add strucio`): re-exports `strucio-core` at root, plus `async_io` (`async` feature) and `wire` (`wire` feature). |
| `strucio-core` | yes | Pure Rust synchronous core: `Frame`, `FrameBatchF32`, `Constraint`, `Volume`, `AnyReader`, `CancelToken`, format detection, geometry metrics, atomic export. |
| `strucio-async` | yes | Bounded 3-stage asynchronous export pipeline (`ExportJob`, `AsyncWriter`, backpressure, `zlib-rs` gzip & `zstd` compression, atomic publish). |
| `strucio-wire` | yes | Pure-bytes binary wire codec (`CWB1` / `CWS1`, `raw` and `qdelta16-split-v1`). |
| `strucio-cli` | yes | Standalone CLI (`info`, `energies`, `convert`, `slice`, `dump-wire`) with `mimalloc` on `musl` targets. |
| `strucio-py` | `publish = false` | PyO3 + NumPy (`abi3-py311`) extension module published to PyPI via `maturin`. |

## Supported Formats

- **Read & Write**: `extxyz` / `xyz`, `POSCAR` / `CONTCAR` (`vasp`), ASE `.traj` (ULM v3), Materials Studio `.xsd`
- **Read-only**: ASE `.db` (SQLite, `ase-db` feature enabled by default), `XDATCAR`, `OUTCAR`, `vasprun.xml`, `CIF`, `PDB`, `LAMMPS` (`dump` / `data`), `Gaussian Cube`, `CHGCAR` / `LOCPOT` / `ELFCAR`, `XSF`, DMol `.arc`

## Python Usage

`strucio` separates its zero-dependency native `Frame` API from its optional ASE drop-in layer:

```python
# Zero-dependency native Frame API (does not import numpy or ase)
import strucio

reader = strucio.open("md.traj")
frame = strucio.read("md.traj", index=-1)
strucio.write("out.extxyz", (reader[i] for i in range(len(reader))), compress="zstd")
```

```python
# Drop-in replacement for `from ase.io import read, iread, write`
from strucio.aseio import iread, read, write

atoms = read("md.traj")              # returns ase.Atoms (last frame)
subset = read("md.extxyz@0:10:2")    # supports ASE slice & @index syntax
write("out.vasp", atoms, format="vasp", direct=True)
```

Install ASE interoperability extras with:

```bash
pip install "strucio[ase]"
```

Prebuilt PyPI wheels use Python's Stable ABI (`cp311-abi3`), so a single wheel per platform works natively on CPython **3.11, 3.12, 3.13, and newer** — no separate per-version wheel is needed.

## Build & Test

```bash
cargo test --workspace
cargo build --release -p strucio-cli
```

Python development build and tests:

```bash
maturin develop --release
pytest tests/
```

## License

MIT — see [LICENSE](LICENSE).
