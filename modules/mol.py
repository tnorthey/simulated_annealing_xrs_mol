import math
import numpy as np
from numpy.typing import NDArray, DTypeLike

_PERIODIC_TABLE = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8,
    "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15,
    "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Sc": 21, "Ti": 22,
    "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29,
    "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43,
    "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57,
    "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64,
    "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
    "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78,
    "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83, "Po": 84, "At": 85,
    "Rn": 86, "Fr": 87, "Ra": 88, "Ac": 89, "Th": 90, "Pa": 91, "U": 92,
    "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98, "Es": 99,
    "Fm": 100, "Md": 101, "No": 102, "Lr": 103, "Rf": 104, "Db": 105,
    "Sg": 106, "Bh": 107, "Hs": 108, "Mt": 109, "Ds": 110, "Rg": 111,
    "Cn": 112, "Nh": 113, "Fl": 114, "Mc": 115, "Lv": 116, "Ts": 117, "Og": 118
}


######
class Xyz:
    """methods to manipulate molecular coordinates (xyz)"""

    def __init__(self):
        pass

    def periodic_table(self, element: str):
        """Outputs atomic number for each element in the periodic table"""
        return _PERIODIC_TABLE.get(element)

    # read/write xyz files

    def read_xyz(self, fname: str):
        """Read a .xyz file"""
        with open(fname, "r") as xyzfile:
            xyzheader = int(xyzfile.readline())
            comment = xyzfile.readline()
        xyzmatrix = np.loadtxt(fname, skiprows=2, usecols=[1, 2, 3])
        atomarray = np.loadtxt(fname, skiprows=2, dtype=str, usecols=[0])
        return xyzheader, comment, atomarray, xyzmatrix

    def write_xyz(self, fname: str, comment: str, atoms, xyz):
        """Write .xyz file"""
        natom = len(atoms)
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.shape != (natom, 3):
            raise ValueError(
                f"xyz must have shape (natom, 3) = ({natom}, 3); got {xyz.shape}"
            )
        if not np.isfinite(xyz).all():
            bad = np.argwhere(~np.isfinite(xyz))
            preview = bad[:10].tolist()
            raise ValueError(
                f"Refusing to write non-finite xyz to {fname!r}; "
                f"{bad.shape[0]} non-finite entries (showing up to 10): {preview}"
            )
        atoms = np.asarray(atoms, dtype=str).reshape(natom)
        # Keep mixed types as object array so np.savetxt can apply per-column formats.
        atoms_xyz = np.empty((natom, 4), dtype=object)
        atoms_xyz[:, 0] = atoms
        atoms_xyz[:, 1:] = xyz
        np.savetxt(
            fname,
            atoms_xyz,
            fmt=["%s", "%.16e", "%.16e", "%.16e"],
            delimiter=" ",
            header=str(natom) + "\n" + comment,
            footer="",
            comments="",
        )
        return

    ### distances array

    def distances_array(self, xyz: NDArray):
        """Computes matrix of distances from xyz"""
        natom = xyz.shape[0]  # number of atoms
        dist_array = np.zeros((natom, natom))  # the array of distances
        for i in range(natom):
            dist_array[i, i] = 0
            for j in range(i + 1, natom):
                dist = np.linalg.norm(xyz[i, :] - xyz[j, :])
                dist_array[i, j] = dist
                dist_array[j, i] = dist  # opposite elements are equal
        return dist_array

    def rmsd_atoms(self, xyz: NDArray, xyz_: NDArray, indices):
        """RMSD between xyz and xyz_ for atom indices"""
        natoms = len(indices)
        rmsd = 0.0
        for index in indices:
            rmsd += np.sum((xyz[index, :] - xyz_[index, :]) ** 2)
        rmsd = (rmsd / natoms) ** 0.5
        return rmsd

    def rmsd_kabsch(self, xyz, xyz_, indices):
        """RMSD between xyz and xyz_ for atom indices"""
        # Take the indices for xyz.
        # IMPORTANT: copy to avoid mutating caller arrays (slicing can return views).
        xyz = np.array(xyz[indices, :], dtype=float, copy=True)
        xyz_ = np.array(xyz_[indices, :], dtype=float, copy=True)
        # centre them (remove effect of translations)
        xyz -= xyz.mean(axis=0)
        xyz_ -= xyz_.mean(axis=0)
        # Kabsch algorithm (no SciPy dependency)
        # Compute optimal rotation R that minimizes ||xyz R - xyz_||_F
        # For row vectors the minimiser is R = U diag(1, 1, d) Vt with H = U S Vt
        # and d = sign(det(U Vt)) (proper rotation, no reflection).
        H = xyz.T @ xyz_
        U, S, Vt = np.linalg.svd(H)
        d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
        Rmat = U @ np.diag([1.0, 1.0, d]) @ Vt
        xyz_rot = xyz @ Rmat
        diff = xyz_rot - xyz_
        rmsd = np.sqrt(np.sum(diff * diff) / xyz.shape[0])
        return rmsd, Rmat

    def mapd_function(self, xyz, xyz_, indices, bond_print=False):
        """calculate MAPD as defined in Yong et al. Faraday Disc. (2021)"""
        # MAPD is calculated between structures xyz and xyz_
        # indices: calculates MAPD for specified atomic indices
        nind = len(indices)
        mapd = 0
        for i in range(nind):
            for j in range(i + 1, nind):
                rij = np.linalg.norm(xyz[indices[i], :] - xyz[indices[j], :])
                rij_ = np.linalg.norm(xyz_[indices[i], :] - xyz_[indices[j], :])
                delta = np.abs(rij - rij_)
                if bond_print:
                    print("r_{%i, %i}^' : %10.9f" % (i, j, rij))
                    print("r_{%i, %i}^0 : %10.9f" % (i, j, rij_))
                    print("  |delta_{%i, %i}|  : %10.9f" % (i, j, delta))
                mapd += delta / rij_
        mapd *= 100 / (nind * (nind - 1) / 2)
        return mapd

    def mapd_distances(self, rij, rij_, bond_print):
        """calculate MAPD as defined in Yong et al. Faraday Disc. (2021)"""
        # MAPD is calculated between distance arrays rij, rij_
        nind = rij.shape[0]
        mapd = 0
        for i in range(nind):
            for j in range(i + 1, nind):
                r1 = rij[i, j]
                r0 = rij_[i, j]
                delta = np.abs(r1 - r0)
                if bond_print:
                    print("r_{%i, %i}^' : %10.9f" % (i, j, r1))
                    print("r_{%i, %i}^0 : %10.9f" % (i, j, r0))
                    print("  |delta_{%i, %i}|  : %10.9f" % (i, j, delta))
                mapd += delta / r0
        mapd *= 100 / (nind * (nind - 1) / 2)
        return mapd



### End Molecule class section
