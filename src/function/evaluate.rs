//! Provides functions that don't have a numerical solution and must
//! be solved computationally (e.g. evaluation of a polynomial)

/// Evaluates a polynomial at `z` where `coeff` are the coefficients
/// to a polynomial of order `k` where `k` is the length of `coeff` and the
/// coefficient
/// to the `k`th power is the `k`th element in coeff. E.g. [3,-1,2] equates to
/// `2z^2 - z + 3`
///
/// # Remarks
///
/// Returns 0 for a 0 length coefficient slice
#[inline(always)]
pub fn polynomial(z: f64, coeff: &[f64]) -> f64 {
    // Use Estrin's scheme for common low-degree slices (covering all rational
    // approximations in `function::erf`, lengths 4..=11) to break Horner's
    // serial multiply-add latency chain without requiring hardware FMA.
    match coeff {
        [] => 0.0,
        &[c0] => c0,
        &[c0, c1] => c0 + z * c1,
        &[c0, c1, c2] => (c0 + z * c1) + (z * z) * c2,
        &[c0, c1, c2, c3] => (c0 + z * c1) + (z * z) * (c2 + z * c3),
        &[c0, c1, c2, c3, c4] => {
            let z2 = z * z;
            let z4 = z2 * z2;
            ((c0 + z * c1) + z2 * (c2 + z * c3)) + z4 * c4
        }
        &[c0, c1, c2, c3, c4, c5] => {
            let z2 = z * z;
            let z4 = z2 * z2;
            let p0 = c0 + z * c1;
            let p1 = c2 + z * c3;
            let p2 = c4 + z * c5;
            (p0 + z2 * p1) + z4 * p2
        }
        &[c0, c1, c2, c3, c4, c5, c6] => {
            let z2 = z * z;
            let z4 = z2 * z2;
            let p0 = c0 + z * c1;
            let p1 = c2 + z * c3;
            let p2 = c4 + z * c5;
            let q0 = p0 + z2 * p1;
            let q1 = p2 + z2 * c6;
            q0 + z4 * q1
        }
        &[c0, c1, c2, c3, c4, c5, c6, c7] => {
            let z2 = z * z;
            let z4 = z2 * z2;
            let p0 = c0 + z * c1;
            let p1 = c2 + z * c3;
            let p2 = c4 + z * c5;
            let p3 = c6 + z * c7;
            let q0 = p0 + z2 * p1;
            let q1 = p2 + z2 * p3;
            q0 + z4 * q1
        }
        &[c0, c1, c2, c3, c4, c5, c6, c7, c8] => {
            let z2 = z * z;
            let z4 = z2 * z2;
            let p0 = c0 + z * c1;
            let p1 = c2 + z * c3;
            let p2 = c4 + z * c5;
            let p3 = c6 + z * c7;
            let q0 = p0 + z2 * p1;
            let q1 = p2 + z2 * p3;
            q0 + z4 * (q1 + z4 * c8)
        }
        &[c0, c1, c2, c3, c4, c5, c6, c7, c8, c9] => {
            let z2 = z * z;
            let z4 = z2 * z2;
            let p0 = c0 + z * c1;
            let p1 = c2 + z * c3;
            let p2 = c4 + z * c5;
            let p3 = c6 + z * c7;
            let q0 = p0 + z2 * p1;
            let q1 = p2 + z2 * p3;
            q0 + z4 * (q1 + z4 * (c8 + z * c9))
        }
        &[c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10] => {
            let z2 = z * z;
            let z4 = z2 * z2;
            let p0 = c0 + z * c1;
            let p1 = c2 + z * c3;
            let p2 = c4 + z * c5;
            let p3 = c6 + z * c7;
            let q0 = p0 + z2 * p1;
            let q1 = p2 + z2 * p3;
            let q2 = (c8 + z * c9) + z2 * c10;
            q0 + z4 * (q1 + z4 * q2)
        }
        _ => polynomial_long(z, coeff),
    }
}

#[inline(never)]
fn polynomial_long(z: f64, coeff: &[f64]) -> f64 {
    let z2 = z * z;
    let z4 = z2 * z2;
    let (chunks, rem) = coeff.as_chunks::<4>();
    let mut acc = rem.iter().rev().fold(0_f64, |acc, &val| acc * z + val);
    for &[c0, c1, c2, c3] in chunks.iter().rev() {
        let block = (c0 + z * c1) + z2 * (c2 + z * c3);
        acc = acc * z4 + block;
    }
    acc
}

#[rustfmt::skip]
#[cfg(test)]
mod tests {

    // these tests probably could be more robust
    #[test]
    fn test_polynomial() {
        let empty: [f64; 0] = [];
        assert_eq!(super::polynomial(2.0, &empty), 0.0);

        let zero = [0.0];
        assert_eq!(super::polynomial(2.0, &zero), 0.0);

        let mut coeff = [1.0, 0.0, 5.0];
        assert_eq!(super::polynomial(2.0, &coeff), 21.0);

        coeff = [-5.0, -2.0, 3.0];
        assert_eq!(super::polynomial(2.0, &coeff), 3.0);
        assert_eq!(super::polynomial(-2.0, &coeff), 11.0);

        let large_coeff = [-1.35e3, 2.5e2, 8.0, -4.0, 1e2, 3.0];
        assert_eq!(super::polynomial(5.0, &large_coeff), 71475.0);
        assert_eq!(super::polynomial(-5.0, &large_coeff), 51225.0);

        coeff = [f64::INFINITY, -2.0, 3.0];
        assert_eq!(super::polynomial(2.0, &coeff), f64::INFINITY);
        assert_eq!(super::polynomial(-2.0, &coeff), f64::INFINITY);

        coeff = [f64::NEG_INFINITY, -2.0, 3.0];
        assert_eq!(super::polynomial(2.0, &coeff), f64::NEG_INFINITY);
        assert_eq!(super::polynomial(-2.0, &coeff), f64::NEG_INFINITY);

        coeff = [f64::NAN, -2.0, 3.0];
        assert!(super::polynomial(2.0, &coeff).is_nan());
        assert!(super::polynomial(-2.0, &coeff).is_nan());
    }

    #[test]
    fn test_polynomial_degrees_match_horner() {
        let horner = |z: f64, coeff: &[f64]| {
            coeff.iter().rev().fold(0_f64, |acc, &val| acc * z + val)
        };
        let all_coeffs: [f64; 16] = [
            1.25, -0.5, 0.75, -0.25, 0.125, -0.0625, 0.03125, -0.015625,
            0.0078125, -0.00390625, 0.001953125, -0.0009765625, 0.5, -0.25, 0.125, -0.0625,
        ];
        // Dyadic z values give exact binary64 results across every degree 0..=15.
        for len in 0..=all_coeffs.len() {
            let c = &all_coeffs[..len];
            for &z in &[-2.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
                assert_eq!(
                    super::polynomial(z, c),
                    horner(z, c),
                    "exact mismatch at len={len}, z={z}"
                );
            }
            // Non-dyadic inputs stay within a few ULPs of Horner.
            for &z in &[-0.9, -0.37, 0.13, 0.73, 1.41] {
                let got = super::polynomial(z, c);
                let expected = horner(z, c);
                let tol = 1e-13 * (1.0 + expected.abs());
                assert!(
                    (got - expected).abs() <= tol,
                    "approx mismatch at len={len}, z={z}: got={got}, expected={expected}"
                );
            }
        }
    }
}
