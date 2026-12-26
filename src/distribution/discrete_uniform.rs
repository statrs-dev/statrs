use crate::distribution::{Discrete, DiscreteCDF};
use crate::statistics::*;
#[cfg(not(feature = "std"))]
use num_traits::Float as _;

/// Implements the [Discrete
/// Uniform](https://en.wikipedia.org/wiki/Discrete_uniform_distribution)
/// distribution
///
/// # Examples
///
/// ```
/// use statrs::distribution::{DiscreteUniform, Discrete};
/// use statrs::statistics::Distribution;
///
/// let n = DiscreteUniform::new(0, 5).unwrap();
/// assert_eq!(n.mean().unwrap(), 2.5);
/// assert_eq!(n.pmf(3), 1.0 / 6.0);
/// ```
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct DiscreteUniform {
    min: i64,
    max: i64,
}

/// Represents the errors that can occur when creating a [`DiscreteUniform`].
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub enum DiscreteUniformError {
    /// The maximum is less than the minimum.
    MinMaxInvalid,
}

impl core::fmt::Display for DiscreteUniformError {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        match self {
            DiscreteUniformError::MinMaxInvalid => write!(f, "Maximum is less than minimum"),
        }
    }
}

impl core::error::Error for DiscreteUniformError {}

impl DiscreteUniform {
    /// Constructs a new discrete uniform distribution with a minimum value
    /// of `min` and a maximum value of `max`.
    ///
    /// # Errors
    ///
    /// Returns an error if `max < min`
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::DiscreteUniform;
    ///
    /// let mut result = DiscreteUniform::new(0, 5);
    /// assert!(result.is_ok());
    ///
    /// result = DiscreteUniform::new(5, 0);
    /// assert!(result.is_err());
    /// ```
    pub fn new(min: i64, max: i64) -> Result<DiscreteUniform, DiscreteUniformError> {
        if max < min {
            Err(DiscreteUniformError::MinMaxInvalid)
        } else {
            Ok(DiscreteUniform { min, max })
        }
    }

    /// Returns the minimum value in the domain of the discrete uniform
    /// distribution
    ///
    /// # Remarks
    ///
    /// This is the same value as the minimum passed into the constructor
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::DiscreteUniform;
    ///
    /// let n = DiscreteUniform::new(0, 5).unwrap();
    /// assert_eq!(n.min(), 0);
    /// ```
    pub fn min(&self) -> i64 {
        self.min
    }

    /// Returns the maximum value in the domain of the discrete uniform
    /// distribution
    ///
    /// # Remarks
    ///
    /// This is the same value as the maximum passed into the constructor
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::DiscreteUniform;
    ///
    /// let n = DiscreteUniform::new(0, 5).unwrap();
    /// assert_eq!(n.max(), 5);
    /// ```
    pub fn max(&self) -> i64 {
        self.max
    }

    // The inclusive range can contain up to 2^64 values.
    fn count(&self) -> i128 {
        i128::from(self.max) - i128::from(self.min) + 1
    }
}

impl core::fmt::Display for DiscreteUniform {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Uni([{}, {}])", self.min, self.max)
    }
}

#[cfg(feature = "rand")]
#[cfg_attr(docsrs, doc(cfg(feature = "rand")))]
impl ::rand::distr::Distribution<i64> for DiscreteUniform {
    fn sample<R: ::rand::Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        ::rand::RngExt::random_range(rng, self.min..=self.max)
    }
}

#[cfg(feature = "rand")]
#[cfg_attr(docsrs, doc(cfg(feature = "rand")))]
impl ::rand::distr::Distribution<f64> for DiscreteUniform {
    fn sample<R: ::rand::Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        ::rand::RngExt::sample::<i64, _>(rng, self) as f64
    }
}

impl DiscreteCDF<i64, f64> for DiscreteUniform {
    /// Calculates the cumulative distribution function for the
    /// discrete uniform distribution at `x`
    ///
    /// # Formula
    ///
    /// ```text
    /// (floor(x) - min + 1) / (max - min + 1)
    /// ```
    fn cdf(&self, x: i64) -> f64 {
        if x < self.min {
            0.0
        } else if x >= self.max {
            1.0
        } else {
            (i128::from(x) - i128::from(self.min) + 1) as f64 / self.count() as f64
        }
    }

    fn sf(&self, x: i64) -> f64 {
        if x < self.min {
            1.0
        } else if x >= self.max {
            0.0
        } else {
            (i128::from(self.max) - i128::from(x)) as f64 / self.count() as f64
        }
    }

    fn inverse_cdf(&self, p: f64) -> i64 {
        assert!((0.0..=1.0).contains(&p), "p must be on [0, 1]");
        if p == 0.0 {
            return self.min;
        }

        let n = self.count();
        let offset = if n <= 1 << f64::MANTISSA_DIGITS {
            // Match the rounded CDF at jumps without doubling an i64 upper bound.
            super::internal::integral_bisection_search(|k| *k as f64 / n as f64, p, 0, n).unwrap()
                - 1
        } else {
            // Adjacent counts can round to the same f64. Compute ceil(p * n) - 1
            // exactly: the 53-bit significand times n fits in i128.
            let (mantissa, exponent, _) = num_traits::Float::integer_decode(p);
            (i128::from(mantissa) * n - 1)
                .checked_shr((-exponent) as u32)
                .unwrap_or(0)
        };
        (i128::from(self.min) + offset) as i64
    }
}

impl Min<i64> for DiscreteUniform {
    /// Returns the minimum value in the domain of the discrete uniform
    /// distribution
    ///
    /// # Remarks
    ///
    /// This is the same value as the minimum passed into the constructor
    fn min(&self) -> i64 {
        self.min
    }
}

impl Max<i64> for DiscreteUniform {
    /// Returns the maximum value in the domain of the discrete uniform
    /// distribution
    ///
    /// # Remarks
    ///
    /// This is the same value as the maximum passed into the constructor
    fn max(&self) -> i64 {
        self.max
    }
}

impl Distribution<f64> for DiscreteUniform {
    /// Returns the mean of the discrete uniform distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// (min + max) / 2
    /// ```
    fn mean(&self) -> Option<f64> {
        Some(self.median())
    }

    /// Returns the variance of the discrete uniform distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// ((max - min + 1)^2 - 1) / 12
    /// ```
    fn variance(&self) -> Option<f64> {
        let n = self.count() as f64;
        Some((n * n - 1.0) / 12.0)
    }

    /// Returns the entropy of the discrete uniform distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// ln(max - min + 1)
    /// ```
    fn entropy(&self) -> Option<f64> {
        Some((self.count() as f64).ln())
    }

    /// Returns the skewness of the discrete uniform distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// 0
    /// ```
    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }
}

impl Median<f64> for DiscreteUniform {
    /// Returns the median of the discrete uniform distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// (max + min) / 2
    /// ```
    fn median(&self) -> f64 {
        (i128::from(self.min) + i128::from(self.max)) as f64 / 2.0
    }
}

impl Mode<Option<i64>> for DiscreteUniform {
    /// Returns the mode for the discrete uniform distribution
    ///
    /// # Remarks
    ///
    /// Since every element has an equal probability, mode simply
    /// returns the middle element
    ///
    /// # Formula
    ///
    /// ```text
    /// N/A // (max + min) / 2 for the middle element
    /// ```
    fn mode(&self) -> Option<i64> {
        Some((i128::from(self.min) + i128::from(self.max)).div_euclid(2) as i64)
    }
}

impl Discrete<i64, f64> for DiscreteUniform {
    /// Calculates the probability mass function for the discrete uniform
    /// distribution at `x`
    ///
    /// # Remarks
    ///
    /// Returns `0.0` if `x` is not in `[min, max]`
    ///
    /// # Formula
    ///
    /// ```text
    /// 1 / (max - min + 1)
    /// ```
    fn pmf(&self, x: i64) -> f64 {
        if x >= self.min && x <= self.max {
            1.0 / self.count() as f64
        } else {
            0.0
        }
    }

    /// Calculates the log probability mass function for the discrete uniform
    /// distribution at `x`
    ///
    /// # Remarks
    ///
    /// Returns `f64::NEG_INFINITY` if `x` is not in `[min, max]`
    ///
    /// # Formula
    ///
    /// ```text
    /// ln(1 / (max - min + 1))
    /// ```
    fn ln_pmf(&self, x: i64) -> f64 {
        if x >= self.min && x <= self.max {
            -(self.count() as f64).ln()
        } else {
            f64::NEG_INFINITY
        }
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::distribution::internal::testing_boiler;

    testing_boiler!(min: i64, max: i64; DiscreteUniform; DiscreteUniformError);

    #[test]
    fn test_create() {
        create_ok(-10, 10);
        create_ok(0, 4);
        create_ok(10, 20);
        create_ok(20, 20);
    }

    #[test]
    fn test_bad_create() {
        create_err(-1, -2);
        create_err(6, 5);
    }

    #[test]
    fn test_mean() {
        let mean = |x: DiscreteUniform| x.mean().unwrap();
        test_exact(-10, 10, 0.0, mean);
        test_exact(0, 4, 2.0, mean);
        test_exact(10, 20, 15.0, mean);
        test_exact(20, 20, 20.0, mean);
    }

    #[test]
    fn test_variance() {
        let variance = |x: DiscreteUniform| x.variance().unwrap();
        test_exact(-10, 10, 36.66666666666666666667, variance);
        test_exact(0, 4, 2.0, variance);
        test_exact(10, 20, 10.0, variance);
        test_exact(20, 20, 0.0, variance);
    }

    #[test]
    fn test_entropy() {
        let entropy = |x: DiscreteUniform| x.entropy().unwrap();
        test_exact(-10, 10, 3.0445224377234229965005979803657054342845752874046093, entropy);
        test_exact(0, 4, 1.6094379124341003746007593332261876395256013542685181, entropy);
        test_exact(10, 20, 2.3978952727983705440619435779651292998217068539374197, entropy);
        test_exact(20, 20, 0.0, entropy);
    }

    #[test]
    fn test_skewness() {
        let skewness = |x: DiscreteUniform| x.skewness().unwrap();
        test_exact(-10, 10, 0.0, skewness);
        test_exact(0, 4, 0.0, skewness);
        test_exact(10, 20, 0.0, skewness);
        test_exact(20, 20, 0.0, skewness);
    }

    #[test]
    fn test_median() {
        let median = |x: DiscreteUniform| x.median();
        test_exact(-10, 10, 0.0, median);
        test_exact(0, 4, 2.0, median);
        test_exact(10, 20, 15.0, median);
        test_exact(20, 20, 20.0, median);
    }

    #[test]
    fn test_mode() {
        let mode = |x: DiscreteUniform| x.mode().unwrap();
        test_exact(-10, 10, 0, mode);
        test_exact(0, 4, 2, mode);
        test_exact(10, 20, 15, mode);
        test_exact(20, 20, 20, mode);
    }

    #[test]
    fn test_pmf() {
        let pmf = |arg: i64| move |x: DiscreteUniform| x.pmf(arg);
        test_exact(-10, 10, 0.04761904761904761904762, pmf(-5));
        test_exact(-10, 10, 0.04761904761904761904762, pmf(1));
        test_exact(-10, 10, 0.04761904761904761904762, pmf(10));
        test_exact(-10, -10, 0.0, pmf(0));
        test_exact(-10, -10, 1.0, pmf(-10));
    }

    #[test]
    fn test_ln_pmf() {
        let ln_pmf = |arg: i64| move |x: DiscreteUniform| x.ln_pmf(arg);
        test_exact(-10, 10, -3.0445224377234229965005979803657054342845752874046093, ln_pmf(-5));
        test_exact(-10, 10, -3.0445224377234229965005979803657054342845752874046093, ln_pmf(1));
        test_exact(-10, 10, -3.0445224377234229965005979803657054342845752874046093, ln_pmf(10));
        test_exact(-10, -10, f64::NEG_INFINITY, ln_pmf(0));
        test_exact(-10, -10, 0.0, ln_pmf(-10));
    }

    #[test]
    fn test_cdf() {
        let cdf = |arg: i64| move |x: DiscreteUniform| x.cdf(arg);
        test_exact(-10, 10, 0.2857142857142857142857, cdf(-5));
        test_exact(-10, 10, 0.5714285714285714285714, cdf(1));
        test_exact(-10, 10, 1.0, cdf(10));
        test_exact(-10, -10, 1.0, cdf(-10));
    }

    #[test]
    fn test_sf() {
        let sf = |arg: i64| move |x: DiscreteUniform| x.sf(arg);
        test_exact(-10, 10, 0.7142857142857142857143, sf(-5));
        test_exact(-10, 10, 0.42857142857142855, sf(1));
        test_exact(-10, 10, 0.0, sf(10));
        test_exact(-10, -10, 0.0, sf(-10));
    }

    #[test]
    fn test_cdf_lower_bound() {
        let cdf = |arg: i64| move |x: DiscreteUniform| x.cdf(arg);
        test_exact(0, 3, 0.0, cdf(-1));
    }

    #[test]
    fn test_sf_lower_bound() {
        let sf = |arg: i64| move |x: DiscreteUniform| x.sf(arg);
        test_exact(0, 3, 1.0, sf(-1));
    }

    #[test]
    fn test_cdf_upper_bound() {
        let cdf = |arg: i64| move |x: DiscreteUniform| x.cdf(arg);
        test_exact(0, 3, 1.0, cdf(5));
    }

    #[test]
    fn test_probabilities_near_integer_bounds() {
        for min in [i64::MIN, i64::MAX - 3] {
            let d = DiscreteUniform::new(min, min + 3).unwrap();
            assert_eq!(d.cdf(min), 0.25);
            assert_eq!(d.sf(min + 2), 0.25);
            assert_eq!(d.inverse_cdf(0.5), min + 1);
        }
    }

    #[test]
    fn test_full_integer_range() {
        let d = DiscreteUniform::new(i64::MIN, i64::MAX).unwrap();
        let n = 2.0_f64.powi(64);
        assert_eq!(d.pmf(0), 1.0 / n);
        assert_eq!(d.ln_pmf(0), -n.ln());
        assert_eq!(d.cdf(i64::MIN), 1.0 / n);
        assert_eq!(d.sf(i64::MAX - 1), 1.0 / n);
        assert_eq!(d.entropy(), Some(n.ln()));
        assert_eq!(d.variance(), Some(n * n / 12.0));
        assert_eq!(d.mean(), Some(-0.5));
        assert_eq!(d.median(), -0.5);
        assert_eq!(d.mode(), Some(-1));
        assert_eq!(d.inverse_cdf(0.5), -1);
    }

    #[test]
    fn test_inverse_cdf_wide_odd_range() {
        let d = DiscreteUniform::new(-i64::MAX, i64::MAX).unwrap();
        assert_eq!(d.inverse_cdf(0.5), 0);
        assert_eq!(d.inverse_cdf(0.0), d.min());
        assert_eq!(d.inverse_cdf(1.0), d.max());
        assert_eq!(d.inverse_cdf(f64::MIN_POSITIVE), d.min());
    }

    #[test]
    fn test_midpoint_near_integer_bounds() {
        for min in [i64::MIN, i64::MAX - 3] {
            let d = DiscreteUniform::new(min, min + 3).unwrap();
            assert_eq!(d.mean(), Some(min as f64));
            assert_eq!(d.median(), min as f64);
            assert_eq!(d.mode(), Some(min + 1));
        }
    }

    #[test]
    fn test_inverse_cdf() {
        let invcdf = |arg: f64| move |x: DiscreteUniform| x.inverse_cdf(arg);
        test_exact(0, 0, 0, invcdf(0.5));
        test_exact(0, 0, 0, invcdf(1.));
        test_exact(0, 5, 2, invcdf(0.5));
        test_exact(0, 9, 0, invcdf(0.1));
        test_exact(3, 10, 3, invcdf(0.005));
        test_exact(3, 10, 10, invcdf(0.9995));
    }
}
