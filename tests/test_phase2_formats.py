from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import strucio
from strucio.ase_bridge import to_atoms


def test_xsd_roundtrip_and_real_ase_interop(tmp_path: Path) -> None:
    ase_io = pytest.importorskip("ase.io")
    from ase import Atoms
    from ase.constraints import FixAtoms

    # Real ASE -> XSD -> Rust
    atoms = Atoms(
        "Si2O",
        positions=[[0.0, 0.0, 0.0], [1.35, 1.35, 1.35], [2.7, 0.0, 0.0]],
        cell=[5.43, 5.43, 5.43],
        pbc=True,
    )
    atoms.set_constraint(FixAtoms(indices=[0]))
    ase_xsd = tmp_path / "from_ase.xsd"
    ase_io.write(ase_xsd, atoms, format="xsd")

    r = strucio.open(str(ase_xsd))
    assert r.format == "xsd"
    assert len(r) == 1
    f = r[0]
    assert f.numbers.tolist() == [14, 14, 8]
    np.testing.assert_allclose(f.cell, atoms.cell.array, atol=1e-4)
    np.testing.assert_allclose(f.positions, atoms.positions, atol=1e-4)
    assert f.pbc == (True, True, True)
    # Note: ASE 3.29's own XSD writer drops FixAtoms; test FixAtoms roundtrip via Rust writer -> Rust & ASE readers.
    f_fixed = strucio.Frame(
        numbers=f.numbers,
        positions=f.positions,
        cell=f.cell,
        pbc=f.pbc,
        constraints=[{"name": "FixAtoms", "kwargs": {"indices": [0]}}],
    )

    # Rust AsyncWriter -> XSD -> Rust & Real ASE
    rust_xsd = tmp_path / "from_rust.xsd"
    writer = strucio.AsyncWriter(str(rust_xsd), format="xsd")
    writer.push(f_fixed)
    res = writer.finish()
    assert res["frames_written"] == 1

    r_back = strucio.open(str(rust_xsd))
    assert r_back[0].constraints[0]["name"] == "FixAtoms"
    assert r_back[0].constraints[0]["kwargs"]["indices"] == [0]

    atoms_back = ase_io.read(rust_xsd, format="xsd")
    assert atoms_back.get_atomic_numbers().tolist() == [14, 14, 8]
    np.testing.assert_allclose(atoms_back.cell.array, atoms.cell.array, atol=1e-4)
    np.testing.assert_allclose(atoms_back.positions, atoms.positions, atol=1e-4)
    assert list(atoms_back.pbc) == [True, True, True]
    # ASE 3.29's built-in XSD reader/writer does not parse CompleteRestriction/FixAtoms;
    # Materials Studio restriction roundtrip is verified via r_back above.


def test_xsd_molecule_export_and_ase_read(tmp_path: Path) -> None:
    ase_io = pytest.importorskip("ase.io")

    mol = strucio.Frame(
        numbers=np.array([8, 1, 1], dtype=np.int32),
        positions=np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]),
        pbc=(False, False, False),
        arrays={
            "xsd_charge": np.array([-0.8, 0.4, 0.4], dtype=np.float64),
            "xsd_spin": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        },
    )
    out = tmp_path / "water.xsd"
    w = strucio.AsyncWriter(str(out), format="xsd")
    w.push(mol)
    w.finish()

    r = strucio.open(str(out))
    f = r[0]
    assert f.pbc == (False, False, False)
    np.testing.assert_allclose(f.arrays["xsd_charge"], [-0.8, 0.4, 0.4], atol=1e-5)

    atoms = ase_io.read(out, format="xsd")
    assert atoms.get_chemical_formula() == "H2O"
    assert not any(atoms.pbc)


def test_ase_db_real_ase_v9_read_only(tmp_path: Path) -> None:
    ase_db = pytest.importorskip("ase.db")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixAtoms

    db_path = tmp_path / "real.db"
    with ase_db.connect(db_path) as db:
        a1 = Atoms("H2O", positions=[[0, 0, 0], [0.75, 0.59, 0], [-0.75, 0.59, 0]], cell=[10, 10, 10], pbc=True)
        a1.set_tags([1, 2, 2])
        a1.set_constraint(FixAtoms(indices=[0]))
        a1.calc = SinglePointCalculator(
            a1,
            energy=-14.25,
            free_energy=-14.30,
            forces=[[0.1, 0.0, 0.0], [-0.05, 0.02, 0.0], [-0.05, -0.02, 0.0]],
            stress=[0.01, 0.02, 0.03, 0.004, 0.005, 0.006],
        )
        db.write(a1, key_value_pairs={"label": "water"}, data={"note": "v9-test"})

        a2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 1.8, 0]], cell=[3.6, 3.6, 3.6], pbc=[True, True, False])
        a2.calc = SinglePointCalculator(a2, energy=-7.5)
        db.write(a2, key_value_pairs={"stage": 2})

    before_mtime = os.stat(db_path).st_mtime_ns
    r = strucio.open(str(db_path))
    assert r.format == "ase-db"
    assert len(r) == 2
    assert r.energies() == [-14.25, -7.5]

    f0 = r[0]
    assert f0.numbers.tolist() == [1, 1, 8] or f0.numbers.tolist() == [8, 1, 1]
    assert f0.energy == pytest.approx(-14.25)
    assert f0.free_energy == pytest.approx(-14.30)
    assert f0.forces is not None and f0.forces.shape == (3, 3)
    np.testing.assert_allclose(f0.stress, [0.01, 0.02, 0.03, 0.004, 0.005, 0.006], atol=1e-12)
    assert f0.constraints[0]["name"] == "FixAtoms"
    assert f0.info["label"] == "water"
    assert f0.info["note"] == "v9-test"
    assert f0.pbc == (True, True, True)

    f1 = r[1]
    assert f1.pbc == (True, True, False)
    assert f1.info["stage"] == 2
    assert os.stat(db_path).st_mtime_ns == before_mtime


def test_xdatcar_read_and_export_async(tmp_path: Path) -> None:
    ase_io = pytest.importorskip("ase.io")

    content = """Cu bulk
1.0
3.6 0.0 0.0
0.0 3.6 0.0
0.0 0.0 3.6
Cu
2
Direct configuration=     1
  0.0 0.0 0.0
  0.5 0.5 0.0
Direct configuration=     2
  0.01 0.0 0.0
  0.51 0.5 0.0
"""
    p = tmp_path / "XDATCAR"
    p.write_text(content)

    r = strucio.open(str(p))
    assert r.format == "xdatcar"
    assert len(r) == 2

    ase_frames = ase_io.read(p, index=":", format="vasp-xdatcar")
    for i, af in enumerate(ase_frames):
        rf = to_atoms(r[i])
        np.testing.assert_allclose(rf.cell.array, af.cell.array, atol=1e-6)
        np.testing.assert_allclose(rf.positions, af.positions, atol=1e-6)

    # Async export XDATCAR -> extxyz.zst
    out = tmp_path / "xdatcar_out.extxyz.zst"
    job = strucio.export_async(str(p), str(out), compress="zstd")
    res = job.wait()
    assert res["frames_written"] == 2
    assert out.exists() and out.stat().st_size > 0


def test_cif_and_pdb_real_ase_interop(tmp_path: Path) -> None:
    ase_io = pytest.importorskip("ase.io")
    from ase import Atoms

    bulk = Atoms("NaCl", positions=[[0, 0, 0], [2.82, 2.82, 2.82]], cell=[5.64, 5.64, 5.64], pbc=True)
    cif_path = tmp_path / "nacl.cif"
    ase_io.write(cif_path, bulk, format="cif")

    rc = strucio.open(str(cif_path))
    assert rc.format == "cif"
    assert len(rc) == 1
    fc = rc[0]
    assert sorted(fc.numbers.tolist()) == [11, 17]
    np.testing.assert_allclose(fc.cell, bulk.cell.array, atol=1e-4)

    pdb_path = tmp_path / "traj.pdb"
    f1 = Atoms("H2O", positions=[[0, 0, 0], [0.75, 0.58, 0], [-0.75, 0.58, 0]], cell=[10, 10, 10], pbc=True)
    f2 = f1.copy()
    f2.positions[0, 0] += 0.2
    ase_io.write(pdb_path, [f1, f2], format="proteindatabank")

    rp = strucio.open(str(pdb_path))
    assert rp.format == "pdb"
    assert len(rp) == 2
    np.testing.assert_allclose(rp[1].positions[0, 0], 0.2, atol=1e-3)


def test_outcar_vasprun_lammps_xsf_arc_cube_chgcar(tmp_path: Path) -> None:
    # OUTCAR
    outcar = tmp_path / "OUTCAR"
    outcar.write_text(
        """   VRHFIN =Cu: d10 p1
   ions per type =               2
      direct lattice vectors                 reciprocal lattice vectors
     3.600000000  0.000000000  0.000000000     0.277777778  0.000000000  0.000000000
     0.000000000  3.600000000  0.000000000     0.000000000  0.277777778  0.000000000
     0.000000000  0.000000000  3.600000000     0.000000000  0.000000000  0.277777778
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.100000     -0.200000      0.000000
      1.80000      1.80000      0.00000        -0.100000      0.200000      0.000000
 -----------------------------------------------------------------------------------
  in kB    10.0   20.0   30.0    1.0    2.0    3.0
  free  energy   TOTEN  =        -7.123456 eV
  energy  without entropy=       -7.120000  energy(sigma->0) =       -7.121000
"""
    )
    ro = strucio.open(str(outcar))
    assert ro.format == "outcar"
    assert len(ro) == 1
    assert ro[0].energy == pytest.approx(-7.121, abs=1e-6)
    assert ro[0].free_energy == pytest.approx(-7.123456, abs=1e-6)
    factor = -0.0006241509125883258
    np.testing.assert_allclose(
        ro[0].stress,
        [10.0 * factor, 20.0 * factor, 30.0 * factor, 2.0 * factor, 3.0 * factor, 1.0 * factor],
        rtol=1e-9,
    )

    # CUBE volume
    cube = tmp_path / "rho.cube"
    cube.write_text(
        """Title
Comment
  1    0.000000    0.000000    0.000000
  2    1.000000    0.000000    0.000000
  2    0.000000    1.000000    0.000000
  2    0.000000    0.000000    1.000000
  6    6.000000    0.000000    0.000000    0.000000
  1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0
"""
    )
    rcube = strucio.open(str(cube))
    assert rcube.format == "cube"
    vol = rcube.volume()
    assert vol is not None
    assert vol["shape"] == [2, 2, 2]
    assert vol["data"].shape == (2, 2, 2)
    assert vol["data"].dtype == np.float32
    np.testing.assert_allclose(vol["data"].ravel(), np.arange(1.0, 9.0, dtype=np.float32))

    # CHGCAR volume
    chgcar = tmp_path / "CHGCAR"
    chgcar.write_text(
        """Si
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
Si
1
Direct
0.0 0.0 0.0

  2 2 2
  0.5 1.5 2.5 3.5 4.5 5.5 6.5 7.5
"""
    )
    rchg = strucio.open(str(chgcar))
    assert rchg.format == "chgcar"
    vchg = rchg.volume()
    assert vchg is not None
    assert vchg["shape"] == [2, 2, 2]
    np.testing.assert_allclose(vchg["data"].ravel(), np.arange(0.5, 8.5, dtype=np.float32))

    # LAMMPS dump
    ldump = tmp_path / "md.lammpstrj"
    ldump.write_text(
        """ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id element x y z fx fy fz
2 O 1.0 2.0 3.0 0.1 0.0 0.0
1 H 0.0 0.0 0.0 -0.1 0.0 0.0
"""
    )
    rld = strucio.open(str(ldump))
    assert rld.format == "lammps-dump"
    assert rld[0].numbers.tolist() == [1, 8]

    # LAMMPS data
    ldata = tmp_path / "struct.lmp"
    ldata.write_text(
        """header

2 atoms
2 atom types

0.0 5.0 xlo xhi
0.0 5.0 ylo yhi
0.0 5.0 zlo zhi

Masses

1 1.008 # H
2 15.999 # O

Atoms # charge

2 2 -0.8 1.0 1.0 1.0
1 1  0.4 0.0 0.0 0.0
"""
    )
    rldata = strucio.open(str(ldata))
    assert rldata.format == "lammps-data"
    assert rldata[0].numbers.tolist() == [1, 8]

    # XSF
    xsf = tmp_path / "struct.xsf"
    xsf.write_text(
        """CRYSTAL
PRIMVEC
 4.0 0.0 0.0
 0.0 4.0 0.0
 0.0 0.0 4.0
PRIMCOORD
2 1
14 0.0 0.0 0.0 0.1 0.0 0.0
8  2.0 2.0 2.0 -0.1 0.0 0.0
"""
    )
    rxsf = strucio.open(str(xsf))
    assert rxsf.format == "xsf"
    assert rxsf[0].numbers.tolist() == [14, 8]
    assert rxsf[0].forces is not None

    # vasprun.xml
    vr = tmp_path / "vasprun.xml"
    vr.write_text(
        """<?xml version="1.0" encoding="ISO-8859-1"?>
<modeling>
  <atominfo>
    <array name="atoms">
      <set>
        <rc><c>Si</c><c>1</c></rc>
        <rc><c>O</c><c>2</c></rc>
      </set>
    </array>
  </atominfo>
  <calculation>
    <structure>
      <crystal>
        <varray name="basis">
          <v>4.0 0.0 0.0</v>
          <v>0.0 4.0 0.0</v>
          <v>0.0 0.0 4.0</v>
        </varray>
      </crystal>
      <varray name="positions">
        <v>0.0 0.0 0.0</v>
        <v>0.5 0.5 0.5</v>
      </varray>
    </structure>
    <varray name="forces">
      <v>0.1 0.0 0.0</v>
      <v>-0.1 0.0 0.0</v>
    </varray>
    <energy>
      <i name="e_fr_energy">-10.5</i>
      <i name="e_0_energy">-10.4</i>
    </energy>
  </calculation>
</modeling>
"""
    )
    rvr = strucio.open(str(vr))
    assert rvr.format == "vasprun-xml"
    assert len(rvr) == 1
    assert rvr[0].numbers.tolist() == [14, 8]
    assert rvr[0].energy == pytest.approx(-10.4)
    assert rvr[0].free_energy == pytest.approx(-10.5)

    # DMol3 ARC
    arc = tmp_path / "traj.arc"
    arc.write_text(
        """!BIOSYM archive 3
PBC=ON
Frame 1
!DATE Tue Dec 19 00:00:00 2026
PBC   5.0   5.0   5.0  90.0  90.0  90.0 (P1)
H1    0.0   0.0   0.0 XXXX 1      xx      H   0.000
O1    1.0   0.0   0.0 XXXX 1      xx      O   0.000
end
end
"""
    )
    rarc = strucio.open(str(arc))
    assert rarc.format == "dmol-arc"
    assert len(rarc) == 1
    assert rarc[0].numbers.tolist() == [1, 8]


def test_phase2_codex_regression_checks(tmp_path: Path) -> None:
    ase_io = pytest.importorskip("ase.io")

    # 1. Negative voxel count in CUBE keeps origin/grid/positions in Angstrom
    cube_ang = tmp_path / "ang.cube"
    cube_ang.write_text(
        """Angstrom cube
Comment
  1    1.500000    2.500000    3.500000
 -2    0.500000    0.000000    0.000000
 -2    0.000000    0.500000    0.000000
 -2    0.000000    0.000000    0.500000
  6    6.000000    1.000000    2.000000    3.000000
  1 2 3 4 5 6 7 8
"""
    )
    vol = strucio.open(str(cube_ang)).volume()
    assert vol is not None
    np.testing.assert_allclose(vol["origin"], [1.5, 2.5, 3.5], atol=1e-9)
    np.testing.assert_allclose(vol["grid_vectors"], np.diag([0.5, 0.5, 0.5]), atol=1e-9)
    np.testing.assert_allclose(vol["frame"].positions, [[1.0, 2.0, 3.0]], atol=1e-9)

    # 2. Truncated CHGCAR volumetric grid raises StrucioParseError
    chg_trunc = tmp_path / "CHGCAR_trunc"
    chg_trunc.write_text(
        """Si
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
Si
1
Direct
0.0 0.0 0.0

  2 2 2
  0.1 0.2 0.3
"""
    )
    with pytest.raises(strucio.StrucioParseError):
        strucio.open(str(chg_trunc))

    # 3. XSF invalid force token raises StrucioParseError
    xsf_bad = tmp_path / "bad_force.xsf"
    xsf_bad.write_text(
        """CRYSTAL
PRIMVEC
 4.0 0.0 0.0
 0.0 4.0 0.0
 0.0 0.0 4.0
PRIMCOORD
1 1
14 0.0 0.0 0.0 0.1 bad 0.0
"""
    )
    with pytest.raises(strucio.StrucioParseError):
        strucio.open(str(xsf_bad))

    # 4. DMol3 ARC unknown element raises StrucioParseError
    arc_bad = tmp_path / "bad.arc"
    arc_bad.write_text(
        """!BIOSYM archive 3
PBC=OFF
Frame 1
!DATE Tue Dec 19 00:00:00 2026
Xx1   0.0   0.0   0.0 XXXX 1      xx      Zz   0.000
end
end
"""
    )
    with pytest.raises(strucio.StrucioParseError):
        strucio.open(str(arc_bad))

    # 5. LAMMPS data triclinic cell matches ASE read_lammps_data (xhi-xlo, yhi-ylo, zhi-zlo + xy/xz/yz)
    tri_data = tmp_path / "tri.lmp"
    tri_data.write_text(
        """triclinic test

1 atoms
1 atom types

0.0 10.0 xlo xhi
0.0 8.0 ylo yhi
0.0 6.0 zlo zhi
1.5 0.5 -0.25 xy xz yz

Masses

1 12.011 # C

Atoms # atomic

1 1 1.0 1.0 1.0
"""
    )
    r_tri = strucio.open(str(tri_data))
    a_tri = ase_io.read(tri_data, format="lammps-data", style="atomic")
    np.testing.assert_allclose(r_tri[0].cell, a_tri.cell.array, atol=1e-9)

