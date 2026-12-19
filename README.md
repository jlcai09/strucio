# strucio

High-performance computational chemistry structure parser and asynchronous exporter written in Rust, with a static CLI and PyO3/NumPy Python bindings (`abi3-py311`).

`strucio` focuses strictly on structure/trajectory parsing, indexing, metrics, async export, and pure-bytes wire serialization. SSH transport, authentication, and remote execution live in `chemssh` / `chemssh-launcher`, which consume `strucio` as a library or CLI.

## Workspace Crates

- `strucio-core`: Pure Rust synchronous core (`Frame`, `Constraint`, `Volume`, `CancelToken`, format auto-detection, geometry metrics). **Implemented in Step 1**: `XYZ`/`extxyz` & `POSCAR` parsers/writers. **Planned**: `ASE .traj` ULM (Step 2), additional formats (Phase 2+).
- `strucio-async`: Bounded 3-stage asynchronous export pipeline (`ExportJob`, `AsyncWriter`, backpressure, atomic temp-file publish, `gzip`/`zlib-rs` & `zstd` compression) — *stub, planned for Step 3*.
- `strucio-wire`: Pure-bytes binary wire protocol codec (`CWB1` / `CWS1`, `raw` and `qdelta16-split-v1`) for ChemSSH; no network or SSH code — *stub, planned for Step 3*.
- `strucio-cli`: Standalone CLI (`inspect`, `convert`, `slice`, `metrics`) with `mimalloc` on `musl` targets — *stub, planned for Step 3*.
- `strucio-py`: PyO3 + NumPy (`abi3-py311`, Python >= 3.11) bindings with ASE adapter and `asyncio` integration — *minimal skeleton, planned for Step 4*.

## Build & Test

```bash
cargo test --workspace
cargo build --release -p strucio-cli
```
