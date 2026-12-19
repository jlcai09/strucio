"""End-to-end Python API and ASE parity tests for strucio."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.io import read as ase_read
from ase.io import write as ase_write

import strucio


def _make_sample_frames(n: int = 8) -> list[Atoms]:
    frames: list[Atoms] = []
    for i in range(n):
        atoms = Atoms(
            symbols=["Cu", "Cu", "O"],
            positions=[
                [0.0, 0.0, 0.0],
                [1.8, 0.0, 0.1 * i],
                [0.9, 1.5, 0.2 * i],
            ],
            cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]],
            pbc=[True, True, False],
            tags=[0, 1, 2],
        )
        atoms.set_masses([63.546, 63.546, 15.999])
        atoms.set_initial_magnetic_moments([0.1, -0.1, 0.5])
        atoms.set_initial_charges([0.0, 0.2, -0.2])
        atoms.set_velocities([[0.01 * i, 0.0, 0.0], [0.0, 0.02 * i, 0.0], [0.0, 0.0, 0.03 * i]])
        if i % 2 == 0:
            atoms.set_constraint(
                [
                    FixAtoms(indices=[0]),
                    FixCartesian(1, mask=[True, False, False]),
                ]
            )
        else:
            atoms.set_constraint([FixScaled(0, mask=[True, True, True])])
        atoms.info["step"] = i
        atoms.info["label"] = f"frame_{i}"
        forces = np.array([[5.0, 0.0, 0.0], [0.0, 0.25 + 0.01 * i, 0.0], [0.0, 0.0, 0.1]])
        stress = np.array([0.1, 0.2, 0.3, 0.01, 0.02, 0.03])
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=-10.0 - 0.5 * i,
            free_energy=-10.1 - 0.5 * i,
            forces=forces,
            stress=stress,
        )
        frames.append(atoms)
    return frames


def test_version_and_detect_format():
    assert strucio.__version__ == "0.1.0"
    assert strucio.detect_format("traj.extxyz") == "extxyz"
    assert strucio.detect_format("POSCAR") == "poscar"
    assert strucio.detect_format("run.traj") == "ase-traj"


def test_extxyz_and_traj_parity_with_ase(tmp_path: Path):
    frames = _make_sample_frames(6)
    xyz_path = tmp_path / "md.extxyz"
    traj_path = tmp_path / "md.traj"
    ase_write(str(xyz_path), frames, format="extxyz")
    ase_write(str(traj_path), frames, format="traj")

    r_xyz = strucio.open(str(xyz_path))
    r_traj = strucio.open(str(traj_path))
    assert len(r_xyz) == 6
    assert len(r_traj) == 6
    assert r_xyz.scan_completed and not r_xyz.file_incomplete
    assert r_traj.scan_completed and not r_traj.file_incomplete

    # Negative indexing matches Python / ASE.
    last_f = r_traj[-1]
    assert np.allclose(last_f.positions, frames[-1].get_positions())
    assert last_f.energy == pytest.approx(frames[-1].calc.results["energy"])
    assert last_f.free_energy == pytest.approx(frames[-1].calc.results["free_energy"])
    assert np.allclose(last_f.forces, frames[-1].calc.results["forces"])
    assert np.allclose(last_f.stress, frames[-1].calc.results["stress"])
    assert np.allclose(last_f.masses, frames[-1].get_masses())
    assert np.allclose(last_f.magmoms, frames[-1].get_initial_magnetic_moments())
    assert np.allclose(last_f.charges, frames[-1].get_initial_charges())

    # Energies and fmax (excluding FixAtoms) match ASE reference.
    energies = r_traj.energies()
    assert energies == pytest.approx([f.calc.results["energy"] for f in frames])
    fmax_excl = r_traj.fmax_all(exclude_fixed=True)
    # Atom 0 has force [5, 0, 0] and is fixed in every frame -> excluded fmax is ~0.25..0.30.
    assert fmax_excl[0] == pytest.approx(0.25)
    assert fmax_excl[1] == pytest.approx(0.26)
    fmax_incl = r_traj.fmax_all(exclude_fixed=False)
    assert fmax_incl[0] == pytest.approx(5.0)

    # Roundtrip bridge to ase.Atoms
    atoms_rt = strucio.to_atoms(r_traj[0])
    assert np.allclose(atoms_rt.get_positions(), frames[0].get_positions())
    assert atoms_rt.calc.results["energy"] == pytest.approx(frames[0].calc.results["energy"])
    assert atoms_rt.info["label"] == "frame_0"


def test_poscar_read_and_negative_index_error(tmp_path: Path):
    f0 = _make_sample_frames(1)[0]
    poscar = tmp_path / "POSCAR"
    ase_write(str(poscar), f0, format="vasp")

    r = strucio.open(str(poscar))
    assert len(r) == 1
    assert r.format == "poscar"
    parsed = r[0]
    assert np.allclose(parsed.positions, f0.get_positions(), atol=1e-6)
    assert np.allclose(parsed.cell, f0.cell.array, atol=1e-6)
    with pytest.raises(IndexError):
        _ = r[2]


def test_legacy_pickle_traj_unsupported_and_fallback(tmp_path: Path):
    pkl_traj = tmp_path / "legacy.traj"
    with open(pkl_traj, "wb") as fh:
        pickle.dump({"not_ulm": True}, fh)

    with pytest.raises(strucio.StrucioUnsupportedError) as exc_info:
        strucio.open(str(pkl_traj))
    assert getattr(exc_info.value, "fallback", None) == "ase"


def test_frame_batch_and_cwb1_qdelta16_roundtrip(tmp_path: Path):
    frames = _make_sample_frames(10)
    xyz_path = tmp_path / "batch.extxyz"
    ase_write(str(xyz_path), frames, format="extxyz")

    r = strucio.open(str(xyz_path))
    batch = r.read_batch("1:9:2")
    assert batch.count == 4
    assert batch.n_atoms == 3
    assert batch.positions.shape == (4, 3, 3)
    assert batch.positions.dtype == np.float32
    assert batch.cells.shape == (4, 3, 3)
    assert batch.energy.shape == (4,)
    assert batch.fmax.shape == (4,)

    raw = batch.encode_cwb1(str(xyz_path), "batch.extxyz", "extxyz", start=1, n_frames_total=10, codec="qdelta16")
    assert raw[:4] == b"CWB1"
    dec = strucio.decode_cwb1(raw)
    assert dec["header"]["positions_encoding"] == "qdelta16-split-v1"
    assert dec["header"]["start"] == 1
    assert dec["header"]["n_frames_total"] == 10
    assert dec["header"]["count"] == 4
    assert np.allclose(dec["positions"], batch.positions, atol=2e-3)
    assert np.allclose(dec["energy"], batch.energy)

    # CWS1 stream encode/decode roundtrip
    stream = (
        strucio.encode_cws_header()
        + strucio.encode_cws_chunk(raw)
        + strucio.encode_cws_done(4)
    )
    recs = strucio.decode_cws_stream(stream)
    assert recs[0][0] == "chunk"
    assert recs[0][1] == raw
    assert recs[1][0] == "done"
    assert recs[1][1]["n_frames"] == 4


def test_export_async_and_async_writer(tmp_path: Path):
    frames = _make_sample_frames(12)
    src = tmp_path / "src.traj"
    ase_write(str(src), frames, format="traj")

    out_zst = tmp_path / "filtered.extxyz.zst"
    job = strucio.export_async(
        str(src),
        str(out_zst),
        format="extxyz",
        compress="zstd",
        zstd_level=1,
        workers=2,
        energy_max=-12.0,
    )
    res = job.wait()
    # energy = -10.0 - 0.5*i <= -12.0 => i >= 4 => 8 frames
    assert res["frames_written"] == 8
    assert out_zst.exists()
    assert res["bytes_written"] > 0

    # AsyncWriter push using Frame converted from ASE Atoms
    out_traj = tmp_path / "pushed.traj"
    with strucio.AsyncWriter(str(out_traj), workers=2) as writer:
        for atoms in frames[:5]:
            assert writer.push(strucio.from_atoms(atoms)) is True
    assert out_traj.exists()
    ase_loaded = ase_read(str(out_traj), index=":")
    assert len(ase_loaded) == 5
    for orig, got in zip(frames[:5], ase_loaded):
        assert np.allclose(got.get_positions(), orig.get_positions())
        assert got.calc.results["energy"] == pytest.approx(orig.calc.results["energy"])
        assert [type(c).__name__ for c in got.constraints] == [
            type(c).__name__ for c in orig.constraints
        ]


def test_frame_validation_and_constraints():
    with pytest.raises(strucio.StrucioError):
        strucio.Frame(
            np.array([999], dtype=np.int32),
            np.zeros((1, 3), dtype=np.float64),
        )
    f = strucio.Frame(
        np.array([6, 8], dtype=np.int32),
        np.zeros((2, 3), dtype=np.float64),
        constraints=[
            {"name": "FixAtoms", "kwargs": {"indices": [0]}},
            {"name": "FixCartesian", "kwargs": {"a": 1, "mask": [True, False, True]}},
        ],
    )
    assert f.fixed_indices == [0]
    assert len(f.constraints) == 2


def test_cancel_token_and_high_level_read(tmp_path: Path):
    frames = _make_sample_frames(3)
    src = tmp_path / "small.extxyz"
    ase_write(str(src), frames, format="extxyz")

    tok = strucio.CancelToken()
    assert not tok.is_cancelled()
    tok.cancel()
    assert tok.is_cancelled()
    with pytest.raises(strucio.StrucioCancelledError):
        strucio.open(str(src), cancel=tok)

    f_last = strucio.read(src, index=-1)
    assert isinstance(f_last, strucio.Frame)
    all_frames = strucio.read(src, index=":")
    assert len(all_frames) == 3


def test_import_has_no_eager_numpy_or_ase():
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = "python"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, strucio; assert 'numpy' not in sys.modules; assert 'ase' not in sys.modules",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_custom_arrays_bool_dtype_stress_3x3_and_momenta():
    atoms = Atoms(
        symbols=["C", "O"],
        positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
        cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        pbc=True,
    )
    atoms.arrays["flag"] = np.array([True, False], dtype=np.bool_)
    atoms.arrays["weights"] = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    atoms.arrays["kind"] = ["a", "b"]
    explicit_momenta = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float64)
    atoms.set_momenta(explicit_momenta)
    stress_3x3 = np.array([[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]])
    atoms.calc = SinglePointCalculator(atoms, energy=-5.0, stress=stress_3x3)

    frame = strucio.from_atoms(atoms)
    assert frame.arrays["flag"].dtype == np.bool_
    assert list(frame.arrays["flag"]) == [True, False]
    assert np.allclose(frame.arrays["weights"], atoms.arrays["weights"])
    assert frame.arrays["kind"] == ["a", "b"]
    assert np.allclose(frame.stress, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    rt = strucio.to_atoms(frame)
    assert rt.arrays["flag"].dtype == np.bool_
    assert np.allclose(rt.get_momenta(), explicit_momenta)
    assert np.allclose(rt.arrays["weights"], atoms.arrays["weights"])


def test_async_writer_lock_free_cancel(tmp_path: Path):
    out = tmp_path / "cancelled.extxyz"
    writer = strucio.AsyncWriter(str(out), workers=1, atomic=True)
    writer.cancel()
    f = strucio.Frame(
        np.array([6], dtype=np.int32),
        np.zeros((1, 3), dtype=np.float64),
    )
    with pytest.raises(strucio.StrucioCancelledError):
        writer.push(f, timeout_ms=200)
    with pytest.raises(strucio.StrucioCancelledError):
        writer.finish()
    assert not out.exists()
