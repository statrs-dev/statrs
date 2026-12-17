use crate::distribution::{Continuous, ContinuousCDF};
use crate::function::gamma;
use crate::statistics::*;
#[cfg(not(feature = "std"))]
use num_traits::Float as _;

/// Implements the [Inverse
/// Gamma](https://en.wikipedia.org/wiki/Inverse-gamma_distribution)
/// distribution
///
/// # Examples
///
/// ```
/// use statrs::distribution::{InverseGamma, Continuous};
/// use statrs::statistics::Distribution;
/// use approx::assert_abs_diff_eq;
///
/// let n = InverseGamma::new(1.1, 0.1).unwrap();
/// assert_abs_diff_eq!(n.mean().unwrap(), 1.0, epsilon = 1e-14);
/// assert_abs_diff_eq!(n.pdf(1.0), 0.07554920138253064, epsilon = 1e-15);
/// ```
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct InverseGamma {
    shape: f64,
    rate: f64,
}

/// Represents the errors that can occur when creating an [`InverseGamma`].
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub enum InverseGammaError {
    /// The shape is NaN, infinite, zero or less than zero.
    ShapeInvalid,

    /// The rate is NaN, infinite, zero or less than zero.
    RateInvalid,
}

impl core::fmt::Display for InverseGammaError {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        match self {
            InverseGammaError::ShapeInvalid => {
                write!(f, "Shape is NaN, infinite, zero or less than zero")
            }
            InverseGammaError::RateInvalid => {
                write!(f, "Rate is NaN, infinite, zero or less than zero")
            }
        }
    }
}

impl core::error::Error for InverseGammaError {}

impl InverseGamma {
    /// Constructs a new inverse gamma distribution with a shape (α)
    /// of `shape` and a rate (β) of `rate`
    ///
    /// # Errors
    ///
    /// Returns an error if `shape` or `rate` are `NaN`.
    /// Also returns an error if `shape` or `rate` are not in `(0, +inf)`
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::InverseGamma;
    ///
    /// let mut result = InverseGamma::new(3.0, 1.0);
    /// assert!(result.is_ok());
    ///
    /// result = InverseGamma::new(0.0, 0.0);
    /// assert!(result.is_err());
    /// ```
    pub fn new(shape: f64, rate: f64) -> Result<InverseGamma, InverseGammaError> {
        if shape.is_nan() || shape.is_infinite() || shape <= 0.0 {
            return Err(InverseGammaError::ShapeInvalid);
        }

        if rate.is_nan() || rate.is_infinite() || rate <= 0.0 {
            return Err(InverseGammaError::RateInvalid);
        }

        Ok(InverseGamma { shape, rate })
    }

    /// Returns the shape (α) of the inverse gamma distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::InverseGamma;
    ///
    /// let n = InverseGamma::new(3.0, 1.0).unwrap();
    /// assert_eq!(n.shape(), 3.0);
    /// ```
    pub fn shape(&self) -> f64 {
        self.shape
    }

    /// Returns the rate (β) of the inverse gamma distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::InverseGamma;
    ///
    /// let n = InverseGamma::new(3.0, 1.0).unwrap();
    /// assert_eq!(n.rate(), 1.0);
    /// ```
    pub fn rate(&self) -> f64 {
        self.rate
    }
}

impl core::fmt::Display for InverseGamma {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Inv-Gamma({}, {})", self.shape, self.rate)
    }
}

#[cfg(feature = "rand")]
#[cfg_attr(docsrs, doc(cfg(feature = "rand")))]
impl ::rand::distr::Distribution<f64> for InverseGamma {
    fn sample<R: ::rand::Rng + ?Sized>(&self, r: &mut R) -> f64 {
        1.0 / super::gamma::sample_unchecked(r, self.shape, self.rate)
    }
}

impl ContinuousCDF<f64, f64> for InverseGamma {
    /// Calculates the cumulative distribution function for the inverse gamma
    /// distribution at `x`
    ///
    /// # Formula
    ///
    /// ```text
    /// Γ(α, β / x) / Γ(α)
    /// ```
    ///
    /// where the numerator is the upper incomplete gamma function,
    /// the denominator is the gamma function, `α` is the shape,
    /// and `β` is the rate
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else if x.is_infinite() {
            1.0
        } else {
            gamma::gamma_ur(self.shape, self.rate / x)
        }
    }

    /// Calculates the survival function for the inverse gamma
    /// distribution at `x`
    ///
    /// # Formula
    ///
    /// ```text
    /// Γ(α, β / x) / Γ(α)
    /// ```
    ///
    /// where the numerator is the lower incomplete gamma function,
    /// the denominator is the gamma function, `α` is the shape,
    /// and `β` is the rate
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            1.0
        } else if x.is_infinite() {
            0.0
        } else {
            gamma::gamma_lr(self.shape, self.rate / x)
        }
    }

    /// Calculates the inverse cumulative distribution function for the inverse
    /// gamma distribution at `p`, i.e. the `p`-quantile.
    ///
    /// # Panics
    ///
    /// If `p` is not in `[0, 1]`.
    fn inverse_cdf(&self, p: f64) -> f64 {
        if !(0.0..=1.0).contains(&p) {
            panic!("p must be in [0, 1]")
        }
        if p == 0.0 {
            return self.min();
        }
        if p == 1.0 {
            return self.max();
        }
        // The inverse gamma cdf has no closed-form inverse; solve it with the
        // shared safeguarded Newton search instead of the generic bisection
        // default, which loses precision far into the (very heavy) upper tail.
        super::internal::newton_raphson_quantile(
            p,
            |x| self.cdf(x),
            |x| self.sf(x),
            |x| self.pdf(x),
        )
    }
}

impl Min<f64> for InverseGamma {
    /// Returns the minimum value in the domain of the
    /// inverse gamma distribution representable by a double precision
    /// float
    ///
    /// # Formula
    ///
    /// ```text
    /// 0
    /// ```
    fn min(&self) -> f64 {
        0.0
    }
}

impl Max<f64> for InverseGamma {
    /// Returns the maximum value in the domain of the
    /// inverse gamma distribution representable by a double precision
    /// float
    ///
    /// # Formula
    ///
    /// ```text
    /// f64::INFINITY
    /// ```
    fn max(&self) -> f64 {
        f64::INFINITY
    }
}

impl Distribution<f64> for InverseGamma {
    /// Returns the mean of the inverse distribution
    ///
    /// # None
    ///
    /// If `shape <= 1.0`
    ///
    /// # Formula
    ///
    /// ```text
    /// β / (α - 1)
    /// ```
    ///
    /// where `α` is the shape and `β` is the rate
    fn mean(&self) -> Option<f64> {
        if self.shape <= 1.0 {
            None
        } else {
            Some(self.rate / (self.shape - 1.0))
        }
    }

    /// Returns the variance of the inverse gamma distribution
    ///
    /// # None
    ///
    /// If `shape <= 2.0`
    ///
    /// # Formula
    ///
    /// ```text
    /// β^2 / ((α - 1)^2 * (α - 2))
    /// ```
    ///
    /// where `α` is the shape and `β` is the rate
    fn variance(&self) -> Option<f64> {
        if self.shape <= 2.0 {
            None
        } else {
            let val = self.rate * self.rate
                / ((self.shape - 1.0) * (self.shape - 1.0) * (self.shape - 2.0));
            Some(val)
        }
    }

    /// Returns the entropy of the inverse gamma distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// α + ln(β * Γ(α)) - (1 + α) * ψ(α)
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, `Γ` is the gamma function,
    /// and `ψ` is the digamma function
    fn entropy(&self) -> Option<f64> {
        let entr = self.shape + self.rate.ln() + gamma::ln_gamma(self.shape)
            - (1.0 + self.shape) * gamma::digamma(self.shape);
        Some(entr)
    }

    /// Returns the skewness of the inverse gamma distribution
    ///
    /// # None
    ///
    /// If `shape <= 3`
    ///
    /// # Formula
    ///
    /// ```text
    /// 4 * sqrt(α - 2) / (α - 3)
    /// ```
    ///
    /// where `α` is the shape
    fn skewness(&self) -> Option<f64> {
        if self.shape <= 3.0 {
            None
        } else {
            Some(4.0 * (self.shape - 2.0).sqrt() / (self.shape - 3.0))
        }
    }
}

impl Mode<Option<f64>> for InverseGamma {
    /// Returns the mode of the inverse gamma distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// β / (α + 1)
    /// ```
    ///
    /// /// where `α` is the shape and `β` is the rate
    fn mode(&self) -> Option<f64> {
        Some(self.rate / (self.shape + 1.0))
    }
}

impl Continuous<f64, f64> for InverseGamma {
    /// Calculates the probability density function for the
    /// inverse gamma distribution at `x`
    ///
    /// # Formula
    ///
    /// ```text
    /// (β^α / Γ(α)) * x^(-α - 1) * e^(-β / x)
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, and `Γ` is the gamma function
    fn pdf(&self, x: f64) -> f64 {
        if x <= 0.0 || x.is_infinite() {
            0.0
        } else if self.shape == 1.0 {
            self.rate / (x * x) * (-self.rate / x).exp()
        } else {
            // Evaluate in the log domain: the direct form overflows in
            // `rate^shape` and `gamma(shape)` (both `inf`, giving `NaN`)
            // for ordinary parameters such as shape = rate = 200, even
            // though the density itself is about 5.64 at x = 1.
            self.ln_pdf(x).exp()
        }
    }

    /// Calculates the log probability density function for the
    /// inverse gamma distribution at `x`
    ///
    /// # Formula
    ///
    /// ```text
    /// ln((β^α / Γ(α)) * x^(-α - 1) * e^(-β / x))
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, and `Γ` is the gamma function
    fn ln_pdf(&self, x: f64) -> f64 {
        if x <= 0.0 || x.is_infinite() {
            f64::NEG_INFINITY
        } else if self.shape == 1.0 {
            // ln_gamma(1) = 0 exactly; spelling it out avoids the
            // rounding error of the general form at shape = 1.
            self.rate.ln() - 2.0 * x.ln() - self.rate / x
        } else {
            self.shape * self.rate.ln()
                - gamma::ln_gamma(self.shape)
                - (self.shape + 1.0) * x.ln()
                - self.rate / x
        }
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::distribution::internal::density_util;
    use crate::prec;
    use core::f64::consts as f64_consts;

    testing_boiler!(shape: f64, rate: f64; InverseGamma; InverseGammaError);

    #[test]
    fn test_create() {
        create_ok(0.1, 0.1);
        create_ok(1.0, 1.0);
    }

    #[test]
    fn test_bad_create() {
        test_create_err(0.0, 1.0, InverseGammaError::ShapeInvalid);
        test_create_err(1.0, -1.0, InverseGammaError::RateInvalid);
        create_err(-1.0, 1.0);
        create_err(-100.0, 1.0);
        create_err(f64::NEG_INFINITY, 1.0);
        create_err(f64::NAN, 1.0);
        create_err(1.0, 0.0);
        create_err(1.0, -100.0);
        create_err(1.0, f64::NEG_INFINITY);
        create_err(1.0, f64::NAN);
        create_err(f64::INFINITY, 1.0);
        create_err(1.0, f64::INFINITY);
        create_err(f64::INFINITY, f64::INFINITY);
    }

    #[test]
    fn test_mean() {
        let mean = |x: InverseGamma| x.mean().unwrap();
        test_absolute(1.1, 0.1, 1.0, 1e-14, mean);
        test_absolute(1.1, 1.0, 10.0, 1e-14, mean);
    }

    #[test]
    fn test_mean_with_shape_lte_1() {
        test_none(0.1, 0.1, |dist| dist.mean());
    }

    #[test]
    fn test_variance() {
        let variance = |x: InverseGamma| x.variance().unwrap();
        test_absolute(2.1, 0.1, 0.08264462809917355371901, 1e-15, variance);
        test_absolute(2.1, 1.0, 8.264462809917355371901, 1e-13, variance);
    }

    #[test]
    fn test_variance_with_shape_lte_2() {
        test_none(0.1, 0.1, |dist| dist.variance());
    }

    #[test]
    fn test_entropy() {
        let entropy = |x: InverseGamma| x.entropy().unwrap();
        test_absolute(0.1, 0.1, 11.51625799319234475054, 1e-14, entropy);
        test_absolute(1.0, 1.0, 2.154431329803065721213, 1e-14, entropy);
    }

    #[test]
    fn test_skewness() {
        let skewness = |x: InverseGamma| x.skewness().unwrap();
        test_absolute(3.1, 0.1, 41.95235392680606187966, 1e-13, skewness);
        test_absolute(3.1, 1.0, 41.95235392680606187966, 1e-13, skewness);
        test_exact(5.0, 0.1, 3.464101615137754587055, skewness);
    }

    #[test]
    fn test_skewness_with_shape_lte_3() {
        test_none(0.1, 0.1, |dist| dist.skewness());
    }

    #[test]
    fn test_mode() {
        let mode = |x: InverseGamma| x.mode().unwrap();
        test_exact(0.1, 0.1, 0.09090909090909090909091, mode);
        test_exact(1.0, 1.0, 0.5, mode);
    }

    #[test]
    fn test_min_max() {
        let min = |x: InverseGamma| x.min();
        let max = |x: InverseGamma| x.max();
        test_exact(1.0, 1.0, 0.0, min);
        test_exact(1.0, 1.0, f64::INFINITY, max);
    }

    #[test]
    fn test_pdf() {
        let pdf = |arg: f64| move |x: InverseGamma| x.pdf(arg);
        test_absolute(0.1, 0.1, 0.0628591853882328004197, 1e-15, pdf(1.2));
        test_absolute(0.1, 1.0, 0.0297426109178248997426, 1e-15, pdf(2.0));
        test_exact(1.0, 0.1, 0.04157808822362745501024, pdf(1.5));
        test_exact(1.0, 1.0, 0.3018043114632487660842, pdf(1.2));
    }

    #[test]
    fn test_pdf_for_shape_near_one() {
        let shape = 1.0 + 5e-10;
        let rate = 1.0;
        let x = 1.2_f64;
        let dist = create_ok(shape, rate);
        let expected = rate.powf(shape) * x.powf(-shape - 1.0) * (-rate / x).exp()
            / gamma::gamma(shape);
        prec::assert_relative_eq!(
            dist.pdf(x),
            expected,
            epsilon = 1e-15,
            max_relative = 1e-14
        );
    }

    #[test]
    fn test_ln_pdf() {
        let ln_pdf = |arg: f64| move |x: InverseGamma| x.ln_pdf(arg);
        test_absolute(0.1, 0.1, 0.0628591853882328004197f64.ln(), 1e-15, ln_pdf(1.2));
        test_absolute(0.1, 1.0, 0.0297426109178248997426f64.ln(), 1e-15, ln_pdf(2.0));
        test_exact(1.0, 0.1, 0.04157808822362745501024f64.ln(), ln_pdf(1.5));
        test_exact(1.0, 1.0, 0.3018043114632487660842f64.ln(), ln_pdf(1.2));
    }

    #[test]
    fn test_pdf_ln_pdf_large_shape() {
        // Regression test: the direct form overflowed in `rate^shape` and
        // `gamma(shape)`, returning NaN for ordinary parameters such as
        // shape = rate = 200. References from mpmath (dps=50).
        let cases: &[(f64, f64, f64, f64, f64)] = &[
            // (shape, rate, x, pdf, ln_pdf)
            (200.0, 200.0, 1.0, 5.639545537184164, 1.7298034837498987),
            (1000.0, 1000.0, 1.0, 12.614611348721499, 2.5348557729558402),
            (200.0, 200.0, 2.0, 4.716970602792617e-17, -37.59277980879911),
        ];
        for &(shape, rate, x, expected_pdf, expected_ln_pdf) in cases {
            let dist = create_ok(shape, rate);
            prec::assert_relative_eq!(
                dist.pdf(x),
                expected_pdf,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
            prec::assert_relative_eq!(
                dist.ln_pdf(x),
                expected_ln_pdf,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
        // ln_pdf stays finite where pdf itself underflows to zero
        // (true pdf is about 9.3e-374, below the smallest subnormal).
        let dist = create_ok(200.0, 1.0);
        assert_eq!(dist.pdf(1.0), 0.0);
        prec::assert_relative_eq!(
            dist.ln_pdf(1.0),
            -858.9336698258574,
            epsilon = 1e-12,
            max_relative = 1e-12
        );
    }

    #[test]
    fn test_cdf() {
        let cdf = |arg: f64| move |x: InverseGamma| x.cdf(arg);
        test_absolute(0.1, 0.1, 0.1862151961946054271994, 1e-14, cdf(1.2));
        test_absolute(0.1, 1.0, 0.05859755410986647796141, 1e-14, cdf(2.0));
        test_exact(1.0, 0.1, 0.9355069850316177377304, cdf(1.5));
        test_absolute(1.0, 1.0, 0.4345982085070782231613, 1e-14, cdf(1.2));
    }


    #[test]
    fn test_sf() {
        let sf = |arg: f64| move |x: InverseGamma| x.sf(arg);
        test_absolute(0.1, 0.1, 0.8137848038053936, 1e-14, sf(1.2));
        test_absolute(0.1, 1.0, 0.9414024458901327, 1e-14, sf(2.0));
        test_absolute(1.0, 0.1, 0.0644930149683822, 1e-14, sf(1.5));
        test_absolute(1.0, 1.0, 0.565401791492922, 1e-14, sf(1.2));
    }

    #[test]
    fn test_continuous() {
        density_util::check_continuous_distribution(&create_ok(1.0, 0.5), 0.0, 100.0);
        density_util::check_continuous_distribution(&create_ok(9.0, 2.0), 0.0, 100.0);
    }

    #[test]
    fn test_inverse_cdf_reference() {
        // InverseGamma has no closed-form inverse_cdf, so it exercises the
        // ContinuousCDF default. References are scipy.stats.invgamma.ppf, verified
        // against mpmath (dps=60) to rel err < 4e-15, spanning both tails up to
        // p = 1 - 1e-12 (quantile ~6.4e23) where the old search lost all precision.
        let cases: &[(f64, f64, f64, f64)] = &[
            (1.0, 1.0, 1e-12, 0.03619120682527099),  (1.0, 1.0, 1e-6, 0.07238241365054197),
            (1.0, 1.0, 1e-2, 0.21714724095162594),   (1.0, 1.0, 0.5, f64_consts::LOG2_E), // median = 1/ln 2

            (1.0, 1.0, 0.9999, 9999.499991667344),   (1.0, 1.0, 0.99999999, 99999998.99752413),
            (1.0, 1.0, 0.999999999999, 1000022122209.0044),
            (0.5, 0.5, 1e-12, 0.019667954610891478), (0.5, 0.5, 1e-6, 0.04179182102150894),
            (0.5, 0.5, 1e-2, 0.1507182493011397),    (0.5, 0.5, 0.5, 2.1981093383177344),
            (0.5, 0.5, 0.9999, 63661976.90343876),   (0.5, 0.5, 0.99999999, 6366197659698592.0),
            (0.5, 0.5, 0.999999999999, 6.366479395510921e23),
            (3.0, 2.0, 1e-12, 0.05873305599299108),  (3.0, 2.0, 1e-6, 0.10455237678297954),
            (3.0, 2.0, 1e-2, 0.23792679400084588),   (3.0, 2.0, 0.5, 0.7479262863802241),
            (3.0, 2.0, 0.9999, 23.208303044174563),  (3.0, 2.0, 0.99999999, 510.37275811682616),
            (3.0, 2.0, 0.999999999999, 11006.005315438017),
        ];
        for &(a, b, p, expected) in cases {
            let q = InverseGamma::new(a, b).unwrap().inverse_cdf(p);
            let relerr = ((q - expected) / expected).abs();
            assert!(relerr <= 1e-12, "InverseGamma({a}, {b}).inverse_cdf({p}) = {q}, want {expected} (relerr {relerr:e})");
        }
    }

    #[test]
    fn test_inverse_cdf_round_trip() {
        let ps = [1e-12, 1e-8, 1e-4, 1e-2, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-4, 1.0 - 1e-8, 1.0 - 1e-12];
        for &(a, b) in &[(1.0, 1.0), (0.5, 0.5), (2.0, 1.0), (3.0, 2.0), (5.0, 3.0)] {
            let d = InverseGamma::new(a, b).unwrap();
            for &p in ps.iter() {
                let back = d.cdf(d.inverse_cdf(p));
                assert!((back - p).abs() <= 1e-9 * p, "InverseGamma({a}, {b}) round-trip p={p}: cdf(inverse_cdf(p))={back}");
            }
        }
    }

    #[test]
    fn test_inverse_cdf_deep_lower_tail() {
        // A Newton step on `exp(-rate/x)` only advances `rate/x` by one however
        // far the root is, so without the bisection-progress guard the search
        // runs out of iterations short of it. References from mpmath (dps=60).
        let cases: &[(f64, f64, f64, f64)] = &[
            (1.0, 1.0, 1e-100, 0.0043429448190325185),
            (1.0, 1.0, 1e-200, 0.0021714724095162593),
            (1.0, 1.0, 1e-300, 0.0014476482730108394),
            (0.01, 1.0, 1e-200, 0.00222287682578071),
            (0.01, 1.0, 1e-300, 0.0014711980613782147),
            (100.0, 1.0, 1e-100, 0.0020694527796494867),
            (100.0, 1.0, 1e-200, 0.0013193408747368574),
            (1.0, 400.0, 1e-300, 0.5790593092043358),
            (0.5, 1e6, 1e-200, 2188.7520668986626),
        ];
        for &(a, b, p, expected) in cases {
            let q = InverseGamma::new(a, b).unwrap().inverse_cdf(p);
            let relerr = ((q - expected) / expected).abs();
            assert!(relerr <= 1e-14, "InverseGamma({a}, {b}).inverse_cdf({p}) = {q}, want {expected} (relerr {relerr:e})");
        }
    }

    #[test]
    fn test_inverse_cdf_p0_p1() {
        let d = create_ok(1.0, 1.0);
        assert_eq!(d.inverse_cdf(0.0), d.min());
        assert_eq!(d.inverse_cdf(1.0), d.max());
    }

    #[test]
    #[should_panic(expected = "p must be in [0, 1]")]
    fn test_inverse_cdf_p_above_one() {
        create_ok(1.0, 1.0).inverse_cdf(1.0 + f64::EPSILON);
    }

    #[test]
    #[should_panic(expected = "p must be in [0, 1]")]
    fn test_inverse_cdf_p_below_zero() {
        create_ok(1.0, 1.0).inverse_cdf(-1e-300);
    }
}
