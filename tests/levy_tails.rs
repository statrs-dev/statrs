use statrs::distribution::{ContinuousCDF, Levy};

#[test]
fn subnormal_scale_cdf_and_sf() {
    let scale = f64::from_bits(1);
    let dist = Levy::new(0.0, scale).unwrap();

    // x = c gives erfc(1/sqrt(2)) and erf(1/sqrt(2)).
    assert!((dist.cdf(scale) - 0.3173105078629141).abs() < 1e-15);
    assert!((dist.sf(scale) - 0.6826894921370859).abs() < 1e-15);
}

#[test]
fn survival_probability_survives_underflow_of_squared_argument() {
    let dist = Levy::new(0.0, 1e-300).unwrap();

    // erf(z) ~ 2*z/sqrt(pi) for z << 1.
    let expected = 7.978845608028654e-301;
    assert!((dist.sf(1e300) / expected - 1.0).abs() < 1e-14);
}

#[test]
fn ordinary_scale_and_support_boundaries() {
    let dist = Levy::new(-1.0, 2.0).unwrap();
    assert!((dist.cdf(1.0) - 0.3173105078629141).abs() < 1e-15);
    assert!((dist.sf(1.0) - 0.6826894921370859).abs() < 1e-15);
    assert_eq!(dist.cdf(-1.0), 0.0);
    assert_eq!(dist.sf(-1.0), 1.0);
    assert_eq!(dist.cdf(f64::INFINITY), 1.0);
    assert_eq!(dist.sf(f64::INFINITY), 0.0);
    assert!(dist.cdf(f64::NAN).is_nan());
    assert!(dist.sf(f64::NAN).is_nan());
}
