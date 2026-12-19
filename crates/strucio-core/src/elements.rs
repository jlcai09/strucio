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
