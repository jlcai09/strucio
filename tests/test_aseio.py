"""Tests for `strucio.write` (native Frame) and `strucio.aseio` (ASE drop-in)."""

from __future__ import annotations

import io
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLength, FixBondLengths, FixCartesian
from ase.io import iread as ase_iread
from ase.io import read as ase_read
from ase.io import write as ase_write

import strucio
from strucio import aseio


def _make_frames(n: int = 6) -> list[Atoms]:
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
        atoms.set_constraint(
            [FixAtoms(indices=[0]), FixCartesian(1, mask=[True, False, False])]
        )
        atoms.info["step"] = i
        atoms.info["tag"] = f"s{i}"
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=-10.0 - 0.25 * i,
            forces=np.array([[1.0, 0.0, 0.0], [0.0, 0.2 + 0.01 * i, 0.0], [0.0, 0.0, -0.1]]),
            stress=np.array([0.1, 0.2, 0.3, 0.01, 0.02, 0.03]),
        )
        frames.append(atoms)
    return frames


def test_import_strucio_and_aseio_stays_lazy():
    env = os.environ.copy()
    py_root = str(Path(__file__).resolve().parents[1] / "python")
    env["PYTHONPATH"] = py_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, strucio, strucio.aseio; "
                "assert 'numpy' not in sys.modules, 'numpy imported eagerly'; "
                "assert 'ase' not in sys.modules, 'ase imported eagerly'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0


def test_native_strucio_read_and_write_stay_in_frame_world(tmp_path: Path):
    atoms_list = _make_frames(4)
    src = tmp_path / "src.extxyz"
    ase_write(str(src), atoms_list, format="extxyz")

    # Top-level strucio.read keeps returning Frame.
    last_frame = strucio.read(src)
    assert isinstance(last_frame, strucio.Frame)

    all_frames = strucio.read(src, ":")
    assert len(all_frames) == 4
    assert all(isinstance(f, strucio.Frame) for f in all_frames)

    out_xyz = tmp_path / "out.extxyz"
    summary = strucio.write(out_xyz, (f for f in all_frames))
    assert summary["frames_written"] == 4
    roundtrip = ase_read(str(out_xyz), index=":")
    assert len(roundtrip) == 4
    assert np.allclose(roundtrip[-1].get_positions(), atoms_list[-1].get_positions())
    assert roundtrip[-1].get_potential_energy() == pytest.approx(
        atoms_list[-1].get_potential_energy()
    )

    out_poscar = tmp_path / "POSCAR"
    poscar_atoms = atoms_list[0].copy()
    poscar_atoms.set_constraint(FixAtoms(indices=[0]))
    strucio.write(out_poscar, strucio.from_atoms(poscar_atoms), direct=True)
    p = ase_read(str(out_poscar), format="vasp")
    assert np.allclose(p.get_positions(), poscar_atoms.get_positions(), atol=1e-6)


def test_aseio_read_and_iread_match_ase(tmp_path: Path):
    frames = _make_frames(6)
    xyz_path = tmp_path / "md.extxyz"
    traj_path = tmp_path / "md.traj"
    ase_write(str(xyz_path), frames, format="extxyz")
    ase_write(str(traj_path), frames, format="traj")

    for path in (xyz_path, traj_path):
        # Default index=None returns last frame as ase.Atoms.
        got_last = aseio.read(path)
        ref_last = ase_read(path)
        assert isinstance(got_last, Atoms)
        assert np.allclose(got_last.get_positions(), ref_last.get_positions())
        assert got_last.get_potential_energy() == pytest.approx(ref_last.get_potential_energy())

        # Integer, string integer, slice string, Python slice, "all".
        for idx in (0, -2, "1", ":", "0:5:2", "-2:", slice(1, 5, 2)):
            got = aseio.read(path, index=idx)
            ref = ase_read(path, index=idx)
            if isinstance(ref, Atoms):
                assert isinstance(got, Atoms)
                assert np.allclose(got.get_positions(), ref.get_positions())
            else:
                assert isinstance(got, list) and len(got) == len(ref)
                for g, r in zip(got, ref):
                    assert np.allclose(g.get_positions(), r.get_positions())

        assert len(aseio.read(path, index="all")) == 6

        # @index syntax overrides non-slice index (matching ase.io.formats.parse_filename).
        at_one = aseio.read(f"{path}@2")
        assert isinstance(at_one, Atoms)
        assert np.allclose(at_one.get_positions(), frames[2].get_positions())

        at_override = aseio.read(f"{path}@2", index=0)
        assert isinstance(at_override, Atoms)
        assert np.allclose(at_override.get_positions(), frames[2].get_positions())

        at_slice = aseio.read(f"{path}@1:4")
        assert isinstance(at_slice, list) and len(at_slice) == 3

        # Bool indices match ASE (True -> 1, False -> 0).
        assert np.allclose(aseio.read(path, index=True).get_positions(), frames[1].get_positions())
        assert len(list(aseio.iread(path, index=False))) == 1

        # Explicit format alias.
        got_fmt = aseio.read(path, index=0, format="extxyz" if path == xyz_path else "traj")
        assert isinstance(got_fmt, Atoms)

        # Zero-copy Frame opt-in.
        f0 = aseio.read(path, index=0, as_frame=True)
        assert isinstance(f0, strucio.Frame)

        # iread defaults to all frames.
        it = aseio.iread(path)
        assert iter(it) is it
        got_all = list(it)
        ref_all = list(ase_iread(path))
        assert len(got_all) == len(ref_all) == 6
        assert len(list(aseio.iread(path, index=0))) == 1
        assert len(list(aseio.iread(f"{path}@1:5:2"))) == 2
        assert all(isinstance(f, strucio.Frame) for f in aseio.iread(path, as_frame=True))

    with pytest.raises(IndexError):
        aseio.read(xyz_path, index=99)


def test_aseio_write_formats_and_generators(tmp_path: Path):
    frames = _make_frames(5)

    # Multi-frame extxyz from sequence and from generator.
    out_xyz = tmp_path / "out.extxyz"
    aseio.write(out_xyz, frames)
    got_xyz = ase_read(str(out_xyz), index=":")
    assert len(got_xyz) == 5
    assert np.allclose(got_xyz[3].get_positions(), frames[3].get_positions())
    assert got_xyz[3].get_potential_energy() == pytest.approx(frames[3].get_potential_energy())

    out_gen = tmp_path / "gen.extxyz"
    aseio.write(out_gen, (f for f in frames))
    assert len(ase_read(str(out_gen), index=":")) == 5

    # Single Atoms write (must not iterate Atom elements!).
    single_traj = tmp_path / "single.traj"
    aseio.write(single_traj, frames[0])
    assert len(ase_read(str(single_traj), index=":")) == 1

    # Multi-frame traj.
    out_traj = tmp_path / "out.traj"
    aseio.write(out_traj, frames)
    got_traj = ase_read(str(out_traj), index=":")
    assert len(got_traj) == 5
    assert np.allclose(got_traj[-1].get_positions(), frames[-1].get_positions())

    # POSCAR via ASE alias format="vasp" + direct=True.
    out_pos = tmp_path / "my_struct.vasp"
    pos_frame = frames[0].copy()
    pos_frame.set_constraint(FixAtoms(indices=[0]))
    aseio.write(out_pos, pos_frame, format="vasp", direct=True)
    got_pos = ase_read(str(out_pos), format="vasp")
    assert np.allclose(got_pos.get_positions(), pos_frame.get_positions(), atol=1e-6)

    # XSD round-trip (requires uniform pbc: all True or all False).
    out_xsd = tmp_path / "cell.xsd"
    xsd_frame = frames[0].copy()
    xsd_frame.set_pbc(True)
    xsd_frame.set_constraint(FixAtoms(indices=[0]))
    aseio.write(out_xsd, xsd_frame)
    got_xsd = aseio.read(out_xsd)
    assert len(got_xsd) == 3

    # Single-frame format rejects >1 and 0 frames without leaving output file.
    bad_pos = tmp_path / "bad_POSCAR"
    with pytest.raises(ValueError):
        aseio.write(bad_pos, frames[:2])
    assert not bad_pos.exists()
    with pytest.raises(ValueError):
        aseio.write(bad_pos, [])
    assert not bad_pos.exists()

    # Empty multi-frame extxyz succeeds.
    empty_xyz = tmp_path / "empty.extxyz"
    aseio.write(empty_xyz, [])
    assert empty_xyz.exists()

    # Compressed zstd output via Rust writer.
    zst_xyz = tmp_path / "out.extxyz.zst"
    with pytest.raises(strucio.StrucioUnsupportedError):
        aseio.write(zst_xyz, frames, compress="zstd")
    zst_raw = tmp_path / "compressed_out"
    aseio.write(zst_raw, frames, format="extxyz", compress="zstd")
    assert zst_raw.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"


def test_aseio_fallbacks(tmp_path: Path):
    frames = _make_frames(3)
    xyz_path = tmp_path / "append.extxyz"

    # append=True delegates to ase.io.write.
    aseio.write(xyz_path, frames[:2])
    aseio.write(xyz_path, frames[2], append=True)
    assert len(ase_read(str(xyz_path), index=":")) == 3

    with pytest.raises(strucio.StrucioUnsupportedError):
        aseio.write(xyz_path, frames[0], append=True, fallback_ase=False)

    # File-like StringIO stream falls back to ASE.
    buf = io.StringIO()
    aseio.write(buf, frames[0], format="extxyz")
    buf.seek(0)
    from_stream = aseio.read(buf, format="extxyz")
    assert isinstance(from_stream, Atoms)
    assert len(from_stream) == 3

    # Compressed suffix delegates to ASE.
    gz_path = tmp_path / "frames.xyz.gz"
    aseio.write(gz_path, frames[:2], format="extxyz")
    got_gz = aseio.read(gz_path, index=":")
    assert len(got_gz) == 2

    # Legacy pickle .traj falls back when fallback_ase=True, errors when False.
    pickle_traj = tmp_path / "legacy.traj"
    pickle_traj.write_bytes(pickle.dumps({"legacy": True}))
    with pytest.raises(strucio.StrucioUnsupportedError):
        aseio.read(pickle_traj, fallback_ase=False)

    # Extra format kwargs (e.g. sort=True) delegate to ASE instead of being ignored,
    # and direct=True must be forwarded through fallback instead of dropped.
    sorted_pos = tmp_path / "sorted.vasp"
    aseio.write(sorted_pos, frames[0], format="vasp", direct=True, sort=True)
    assert "Direct" in sorted_pos.read_text()
    got_sorted = ase_read(str(sorted_pos), format="vasp")
    assert len(got_sorted) == 3

    # Unsupported constraint (FixBondLength) delegates to ASE on sequence and frame 0.
    constrained_0 = frames[0].copy()
    constrained_0.set_constraint(FixBondLength(0, 1))
    constrained_1 = frames[1].copy()
    constrained_1.set_constraint(FixBondLength(0, 2))

    seq_traj = tmp_path / "bond_seq.traj"
    aseio.write(seq_traj, [frames[0], constrained_1])
    loaded_seq = ase_read(str(seq_traj), index=":")
    assert len(loaded_seq) == 2
    assert any(isinstance(c, FixBondLengths) for c in loaded_seq[1].constraints)

    gen0_traj = tmp_path / "bond_gen0.traj"
    aseio.write(gen0_traj, (x for x in [constrained_0, frames[1]]))
    loaded_gen0 = ase_read(str(gen0_traj), index=":")
    assert len(loaded_gen0) == 2
    assert any(isinstance(c, FixBondLengths) for c in loaded_gen0[0].constraints)

    # Unsupported constraint on frame > 0 of a non-rewindable generator fails cleanly.
    bad_gen_traj = tmp_path / "bond_gen1.traj"
    with pytest.raises(strucio.StrucioUnsupportedError):
        aseio.write(bad_gen_traj, (x for x in [frames[0], constrained_1]))
    assert not bad_gen_traj.exists()

    # Mismatched explicit format raises when fallback_ase=False.
    with pytest.raises(strucio.StrucioUnsupportedError):
        aseio.read(xyz_path, format="cif", fallback_ase=False)


def test_aseio_atoms_operations_with_emt(tmp_path: Path):
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.optimize import BFGS

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    atoms.rattle(stdev=0.05, seed=42)
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    atoms.info["source"] = "emt_test"
    atoms.calc = EMT()

    ref_energy = atoms.get_potential_energy()
    ref_forces = atoms.get_forces()
    ref_stress = atoms.get_stress()

    for suffix in (".extxyz", ".traj"):
        out_path = tmp_path / f"cu_emt{suffix}"
        aseio.write(out_path, atoms)

        loaded = aseio.read(out_path)
        ref_loaded = ase_read(str(out_path))
        assert isinstance(loaded, Atoms)

        # Cached SinglePointCalculator results and metadata round-trip cleanly.
        assert loaded.get_potential_energy() == pytest.approx(ref_energy, rel=1e-10, abs=1e-8)
        assert np.allclose(loaded.get_forces(), ref_forces, atol=1e-6)
        assert np.allclose(loaded.get_stress(), ref_stress, atol=1e-6)
        assert loaded.info["source"] == "emt_test"
        assert loaded.get_chemical_formula() == ref_loaded.get_chemical_formula()
        assert loaded.get_volume() == pytest.approx(ref_loaded.get_volume())
        assert np.allclose(loaded.cell.cellpar(), ref_loaded.cell.cellpar())
        assert np.allclose(loaded.get_center_of_mass(), ref_loaded.get_center_of_mass())
        assert np.allclose(loaded.get_all_distances(mic=True), ref_loaded.get_all_distances(mic=True))

        # Re-attach EMT and run common Atoms mutations / re-evaluation.
        loaded_emt = loaded.copy()
        ref_emt = ref_loaded.copy()
        for obj in (loaded_emt, ref_emt):
            obj.translate([0.2, -0.1, 0.05])
            obj.wrap()
            obj.rattle(stdev=0.02, seed=7)
            obj.calc = EMT()

        assert loaded_emt.get_potential_energy() == pytest.approx(
            ref_emt.get_potential_energy(), rel=1e-10, abs=1e-8
        )
        assert np.allclose(loaded_emt.get_forces(), ref_emt.get_forces(), atol=1e-6)
        assert np.allclose(loaded_emt.get_stress(), ref_emt.get_stress(), atol=1e-6)

        # Verify FixAtoms zeros forces on fixed indices with EMT.
        f_constrained = loaded_emt.get_forces(apply_constraint=True)
        assert np.allclose(f_constrained[[0, 1]], 0.0)

        # Structural editing: repeat, append, delete, slicing.
        supercell = loaded.repeat((2, 1, 1))
        assert len(supercell) == 2 * len(loaded)
        edited = loaded.copy()
        edited.append("Au")
        assert len(edited) == len(loaded) + 1
        del edited[-1]
        assert len(edited) == len(loaded)
        assert len(loaded[:3]) == 3

        # Re-reading returns independent Atoms (mutating loaded must not change disk data).
        loaded.positions[0] += [1.0, 2.0, 3.0]
        reread = aseio.read(out_path)
        assert np.allclose(reread.positions[0], atoms.positions[0])

    # Run a short BFGS relaxation on an aseio-loaded structure and round-trip its trajectory.
    start_path = tmp_path / "cu_start.traj"
    aseio.write(start_path, atoms)
    relax_atoms = aseio.read(start_path)
    relax_atoms.calc = EMT()

    history: list[Atoms] = []

    def _record() -> None:
        snap = relax_atoms.copy()
        snap.calc = SinglePointCalculator(
            snap,
            energy=relax_atoms.get_potential_energy(),
            forces=relax_atoms.get_forces(apply_constraint=False),
            stress=relax_atoms.get_stress(),
        )
        history.append(snap)

    opt = BFGS(relax_atoms, logfile=None)
    opt.attach(_record, interval=1)
    opt.run(fmax=0.05, steps=5)

    assert len(history) >= 2
    assert history[-1].get_potential_energy() < history[0].get_potential_energy()

    opt_traj = tmp_path / "cu_opt.traj"
    aseio.write(opt_traj, history)
    opt_loaded = aseio.read(opt_traj, index=":")
    assert len(opt_loaded) == len(history)
    assert opt_loaded[-1].get_potential_energy() == pytest.approx(
        history[-1].get_potential_energy()
    )
    assert np.allclose(opt_loaded[-1].get_forces(), history[-1].get_forces())
