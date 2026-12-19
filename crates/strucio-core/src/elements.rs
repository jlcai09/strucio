//! Periodic table lookup matching ASE `chemical_symbols` ordering (Z = 0..=118).

pub const CHEMICAL_SYMBOLS: [&str; 119] = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Return canonical element symbol for atomic number `z`, or `"X"` if out of range.
#[inline]
pub fn symbol_for_number(z: i32) -> &'static str {
    if z >= 0 && (z as usize) < CHEMICAL_SYMBOLS.len() {
        CHEMICAL_SYMBOLS[z as usize]
    } else {
        "X"
    }
}

/// Look up atomic number by element symbol (case-insensitive, ASCII trimmed).
#[inline]
pub fn number_for_symbol(sym: &str) -> Option<i32> {
    let s = sym.trim();
    if s.is_empty() || s.len() > 2 || !s.is_ascii() {
        return None;
    }
    let bytes = s.as_bytes();
    let first = bytes[0].to_ascii_uppercase();
    if bytes.len() == 1 {
        let cand = [first];
        for (z, &el) in CHEMICAL_SYMBOLS.iter().enumerate() {
            if el.as_bytes() == cand {
                return Some(z as i32);
            }
        }
        return None;
    }
    let second = bytes[1].to_ascii_lowercase();
    let cand = [first, second];
    for (z, &el) in CHEMICAL_SYMBOLS.iter().enumerate() {
        if el.as_bytes() == cand {
            return Some(z as i32);
        }
    }
    None
}

/// Standard atomic weights (amu) matching ASE ordering (Z = 0..=118).
pub const ATOMIC_MASSES: [f64; 119] = [
    0.0, 1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180,
    22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078,
    44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,
    69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224,
    92.906, 95.95, 98.0, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71,
    121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24,
    145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05,
    174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59,
    204.38, 207.2, 208.98, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.04,
    231.04, 238.03, 237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0, 257.0,
    258.0, 259.0, 266.0, 267.0, 268.0, 269.0, 270.0, 277.0, 278.0, 281.0,
    282.0, 285.0, 286.0, 289.0, 290.0, 293.0, 294.0, 294.0,
];

/// Return standard atomic weight in amu for atomic number `z`.
#[inline]
pub fn standard_atomic_weight(z: u8) -> f64 {
    ATOMIC_MASSES.get(z as usize).copied().unwrap_or(0.0)
}

/// Fast atomic number lookup directly from a byte slice.
#[inline]
pub fn number_for_bytes(bytes: &[u8]) -> Option<i32> {
    let s = std::str::from_utf8(bytes).ok()?;
    number_for_symbol(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_elements() {
        for z in 0..=118 {
            let sym = symbol_for_number(z);
            assert_eq!(number_for_symbol(sym), Some(z));
        }
        assert_eq!(number_for_symbol("fe"), Some(26));
        assert_eq!(number_for_symbol("FE"), Some(26));
        assert_eq!(number_for_symbol("o"), Some(8));
        assert_eq!(number_for_symbol("Zz"), None);
    }
}
