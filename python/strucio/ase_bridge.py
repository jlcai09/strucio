"""Optional lazy bridge between `strucio.Frame` and `ase.Atoms`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._strucio import Frame

if TYPE_CHECKING:
    from ase import Atoms

_STANDARD_ATOMS_ARRAYS = frozenset(
    {
        "numbers",
        "positions",
        "tags",
        "masses",
        "initial_magmoms",
        "initial_charges",
        "momenta",
    }
)


def to_atoms(frame: Frame) -> Atoms:
    """Convert a `strucio.Frame` into an `ase.Atoms` object."""
    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    kwargs: dict[str, Any] = {
        "numbers": frame.numbers,
        "positions": frame.positions,
        "pbc": frame.pbc,
    }
    if frame.cell is not None:
        kwargs["cell"] = frame.cell
    if frame.masses is not None:
        kwargs["masses"] = frame.masses
    if frame.magmoms is not None:
        kwargs["magmoms"] = frame.magmoms
    if frame.charges is not None:
        kwargs["charges"] = frame.charges
    if frame.tags is not None:
        kwargs["tags"] = frame.tags
    if frame.momenta is not None:
        kwargs["momenta"] = frame.momenta

    atoms = Atoms(**kwargs)

    if frame.velocities is not None and frame.momenta is None:
        atoms.set_velocities(frame.velocities)

    constraints = []
    for c in frame.constraints:
        name = c.get("name")
        kw = c.get("kwargs") or {}
        if name == "FixAtoms":
            constraints.append(FixAtoms(indices=kw["indices"]))
        elif name == "FixCartesian":
            constraints.append(FixCartesian(kw["a"], mask=kw["mask"]))
        elif name == "FixScaled":
            constraints.append(FixScaled(kw["a"], mask=kw["mask"]))
    if constraints:
        atoms.set_constraint(constraints)

    for key, value in frame.info.items():
        atoms.info[key] = value
    for key, value in frame.arrays.items():
        if key not in atoms.arrays:
            atoms.arrays[key] = np.asarray(value)

    results: dict[str, Any] = {}
    if frame.energy is not None:
        results["energy"] = frame.energy
    if frame.free_energy is not None:
        results["free_energy"] = frame.free_energy
    if frame.forces is not None:
        results["forces"] = frame.forces
    if frame.stress is not None:
        results["stress"] = frame.stress
    if results:
        atoms.calc = SinglePointCalculator(atoms, **results)

    return atoms


def from_atoms(atoms: Atoms) -> Frame:
    """Convert an `ase.Atoms` object into a `strucio.Frame`."""
    import numpy as np
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    numbers = np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int32)
    positions = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
    cell_arr = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
    cell = cell_arr if np.any(cell_arr != 0.0) else None
    pbc = tuple(bool(v) for v in atoms.get_pbc())

    energy = None
    free_energy = None
    forces = None
    stress = None
    calc = getattr(atoms, "calc", None)
    if calc is not None and hasattr(calc, "results"):
        res = calc.results
        if "energy" in res and res["energy"] is not None:
            energy = float(res["energy"])
        if "free_energy" in res and res["free_energy"] is not None:
            free_energy = float(res["free_energy"])
        if "forces" in res and res["forces"] is not None:
            forces = np.ascontiguousarray(res["forces"], dtype=np.float64)
        if "stress" in res and res["stress"] is not None:
            s = np.ascontiguousarray(res["stress"], dtype=np.float64)
            if s.shape == (6,):
                stress = s
            elif s.shape == (3, 3):
                # ASE Voigt order: [xx, yy, zz, yz, xz, xy]
                stress = np.array(
                    [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]],
                    dtype=np.float64,
                )

    constraints: list[dict[str, Any]] = []
    for c in atoms.constraints or []:
        if isinstance(c, FixAtoms):
            constraints.append(
                {"name": "FixAtoms", "kwargs": {"indices": [int(i) for i in c.get_indices()]}}
            )
        elif isinstance(c, FixCartesian):
            d = c.todict()
            kw = d.get("kwargs", {})
            a = kw.get("a")
            mask = [bool(x) for x in kw.get("mask", [False, False, False])]
            a_list = a if isinstance(a, (list, tuple)) else [a]
            for idx in a_list:
                constraints.append(
                    {"name": "FixCartesian", "kwargs": {"a": int(idx), "mask": mask}}
                )
        elif isinstance(c, FixScaled):
            d = c.todict()
            kw = d.get("kwargs", {})
            a = kw.get("a")
            mask = [bool(x) for x in kw.get("mask", [False, False, False])]
            a_list = a if isinstance(a, (list, tuple)) else [a]
            for idx in a_list:
                constraints.append(
                    {"name": "FixScaled", "kwargs": {"a": int(idx), "mask": mask}}
                )

    tags = (
        np.ascontiguousarray(atoms.arrays["tags"], dtype=np.int32)
        if "tags" in atoms.arrays
        else None
    )
    masses = (
        np.ascontiguousarray(atoms.arrays["masses"], dtype=np.float64)
        if "masses" in atoms.arrays
        else None
    )
    magmoms = (
        np.ascontiguousarray(atoms.arrays["initial_magmoms"], dtype=np.float64)
        if "initial_magmoms" in atoms.arrays
        and atoms.arrays["initial_magmoms"].ndim == 1
        else None
    )
    charges = (
        np.ascontiguousarray(atoms.arrays["initial_charges"], dtype=np.float64)
        if "initial_charges" in atoms.arrays
        else None
    )
    momenta = (
        np.ascontiguousarray(atoms.arrays["momenta"], dtype=np.float64)
        if "momenta" in atoms.arrays
        else None
    )
    velocities = (
        np.ascontiguousarray(atoms.get_velocities(), dtype=np.float64)
        if atoms.has("momenta") and atoms.has("masses")
        else None
    )

    custom_arrays: dict[str, Any] = {}
    for key, val in atoms.arrays.items():
        if key not in _STANDARD_ATOMS_ARRAYS:
            arr = np.asarray(val)
            if arr.dtype.kind in ("b", "i", "f", "U", "S") and arr.ndim in (1, 2):
                custom_arrays[key] = (
                    arr.tolist() if arr.dtype.kind in ("U", "S") else np.ascontiguousarray(arr)
                )

    return Frame(
        numbers,
        positions,
        cell=cell,
        pbc=pbc,
        energy=energy,
        free_energy=free_energy,
        forces=forces,
        stress=stress,
        velocities=velocities,
        momenta=momenta,
        masses=masses,
        magmoms=magmoms,
        charges=charges,
        tags=tags,
        constraints=constraints or None,
        info=dict(atoms.info) if atoms.info else None,
        arrays=custom_arrays or None,
    )
