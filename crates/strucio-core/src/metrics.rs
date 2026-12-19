//! Cell geometry helpers and `fmax` calculation matching ChemSSH / ASE conventions.

/// Compute `max_i ||F_i||_2` in `f64`, optionally excluding `fixed_indices`.
/// Returns `None` if empty, all atoms fixed, or result is non-finite (matches `_force_max` in ChemSSH).
pub fn compute_fmax(forces: &[f64], n_atoms: usize, fixed_indices: &[usize]) -> Option<f64> {
    let expected = n_atoms.checked_mul(3)?;
    if n_atoms == 0 || forces.len() != expected {
        return None;
    }
    let mut max_sq = -1.0_f64;
    let mut has_movable = false;

    if fixed_indices.is_empty() {
        for i in 0..n_atoms {
            let fx = forces[i * 3];
            let fy = forces[i * 3 + 1];
            let fz = forces[i * 3 + 2];
            let sq = fx * fx + fy * fy + fz * fz;
            if !sq.is_finite() {
                return None;
            }
            if sq > max_sq {
                max_sq = sq;
            }
            has_movable = true;
        }
    } else {
        let mut fixed = vec![false; n_atoms];
        for &idx in fixed_indices {
            if idx < n_atoms {
                fixed[idx] = true;
            }
        }
        for (i, &is_fixed) in fixed.iter().enumerate() {
            if is_fixed {
                continue;
            }
            let fx = forces[i * 3];
            let fy = forces[i * 3 + 1];
            let fz = forces[i * 3 + 2];
            let sq = fx * fx + fy * fy + fz * fz;
            if !sq.is_finite() {
                return None;
            }
            if sq > max_sq {
                max_sq = sq;
            }
            has_movable = true;
        }
    }

    if !has_movable || max_sq < 0.0 {
        None
    } else {
        let out = max_sq.sqrt();
        if out.is_finite() { Some(out) } else { None }
    }
}

/// Determinant of a row-major 3×3 matrix.
#[inline]
pub fn det3(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7])
        - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Volume of a row-major 3×3 cell (`|det(cell)|`).
#[inline]
pub fn cell_volume(cell: &[f64; 9]) -> f64 {
    det3(cell).abs()
}

/// Inverse of a row-major 3×3 matrix; returns `None` if singular or non-finite.
/// Normalizes by `max(|m|)` before inverting to avoid overflow/underflow on extreme scales.
pub fn inv3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let max_abs = m.iter().fold(0.0_f64, |acc, &v| {
        if v.is_finite() {
            acc.max(v.abs())
        } else {
            f64::INFINITY
        }
    });
    if !max_abs.is_finite() || max_abs == 0.0 {
        return None;
    }
    let inv_s = 1.0 / max_abs;
    let s = [
        m[0] * inv_s,
        m[1] * inv_s,
        m[2] * inv_s,
        m[3] * inv_s,
        m[4] * inv_s,
        m[5] * inv_s,
        m[6] * inv_s,
        m[7] * inv_s,
        m[8] * inv_s,
    ];
    let d = det3(&s);
    if !d.is_finite() || d.abs() <= 1e-12 {
        return None;
    }
    let scale = inv_s / d;
    let out = [
        (s[4] * s[8] - s[5] * s[7]) * scale,
        (s[2] * s[7] - s[1] * s[8]) * scale,
        (s[1] * s[5] - s[2] * s[4]) * scale,
        (s[5] * s[6] - s[3] * s[8]) * scale,
        (s[0] * s[8] - s[2] * s[6]) * scale,
        (s[2] * s[3] - s[0] * s[5]) * scale,
        (s[3] * s[7] - s[4] * s[6]) * scale,
        (s[1] * s[6] - s[0] * s[7]) * scale,
        (s[0] * s[4] - s[1] * s[3]) * scale,
    ];
    if out.iter().all(|v| v.is_finite()) {
        Some(out)
    } else {
        None
    }
}

/// Convert fractional coordinates `s` (`3 * N`) to Cartesian `r = s @ cell`.
/// Panics if `frac.len() % 3 != 0`.
pub fn fractional_to_cartesian(frac: &[f64], cell: &[f64; 9]) -> Vec<f64> {
    assert_eq!(
        frac.len() % 3,
        0,
        "fractional coordinate length {} must be divisible by 3",
        frac.len()
    );
    let mut cart = Vec::with_capacity(frac.len());
    for chunk in frac.chunks_exact(3) {
        let (sx, sy, sz) = (chunk[0], chunk[1], chunk[2]);
        cart.push(sx * cell[0] + sy * cell[3] + sz * cell[6]);
        cart.push(sx * cell[1] + sy * cell[4] + sz * cell[7]);
        cart.push(sx * cell[2] + sy * cell[5] + sz * cell[8]);
    }
    cart
}

/// Convert Cartesian coordinates `r` (`3 * N`) to fractional `s = r @ cell^{-1}`.
/// Returns `None` if `cell` is singular or `cart.len() % 3 != 0`.
pub fn cartesian_to_fractional(cart: &[f64], cell: &[f64; 9]) -> Option<Vec<f64>> {
    if cart.len() % 3 != 0 {
        return None;
    }
    let inv = inv3(cell)?;
    let mut frac = Vec::with_capacity(cart.len());
    for chunk in cart.chunks_exact(3) {
        let (x, y, z) = (chunk[0], chunk[1], chunk[2]);
        frac.push(x * inv[0] + y * inv[3] + z * inv[6]);
        frac.push(x * inv[1] + y * inv[4] + z * inv[7]);
        frac.push(x * inv[2] + y * inv[5] + z * inv[8]);
    }
    Some(frac)
}

/// True if cell has non-zero norm in any vector.
#[inline]
pub fn is_nonzero_cell(cell: &[f64; 9]) -> bool {
    cell.iter().any(|&v| v.abs() > 1e-15)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmax_excludes_fixed() {
        let forces = vec![10.0, 0.0, 0.0, 0.0, 3.0, 4.0];
        assert!((compute_fmax(&forces, 2, &[]).unwrap() - 10.0).abs() < 1e-12);
        assert!((compute_fmax(&forces, 2, &[0]).unwrap() - 5.0).abs() < 1e-12);
        assert!(compute_fmax(&forces, 2, &[0, 1]).is_none());
    }

    #[test]
    fn frac_cart_roundtrip() {
        let cell = [5.1, 0.2, 0.0, 0.3, 6.2, 0.1, 0.0, 0.4, 7.3];
        let frac = vec![0.1, 0.25, 0.75, 0.5, 0.5, 0.0];
        let cart = fractional_to_cartesian(&frac, &cell);
        let back = cartesian_to_fractional(&cart, &cell).unwrap();
        for (a, b) in frac.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn small_well_conditioned_cell_invertible_and_bad_len_rejected() {
        let small = [1e-10, 0.0, 0.0, 0.0, 1e-10, 0.0, 0.0, 0.0, 1e-10];
        assert!(inv3(&small).is_some());
        let tiny = [1e-103, 0.0, 0.0, 0.0, 1e-103, 0.0, 0.0, 0.0, 1e-103];
        assert!(inv3(&tiny).is_some());
        assert!(cartesian_to_fractional(&[1.0, 2.0], &small).is_none());
        assert!(compute_fmax(&[], usize::MAX, &[]).is_none());
    }
}
