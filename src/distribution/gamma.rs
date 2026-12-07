use crate::distribution::{Continuous, ContinuousCDF};
use crate::function::gamma;
use crate::prec;
use crate::statistics::*;
#[cfg(not(feature = "std"))]
use num_traits::Float as _;

/// Implements the [Gamma](https://en.wikipedia.org/wiki/Gamma_distribution)
/// distribution
///
/// # Examples
///
/// ```
/// use statrs::distribution::{Gamma, Continuous};
/// use statrs::statistics::Distribution;
/// use statrs::prec;
/// use approx::assert_abs_diff_eq;
///
/// let n = Gamma::new(3.0, 1.0).unwrap();
/// assert_eq!(n.mean().unwrap(), 3.0);
/// assert_abs_diff_eq!(n.pdf(2.0), 0.270670566473225383788, epsilon = 1e-15);
/// ```
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct Gamma {
    shape: f64,
    rate: f64,
}

/// Represents the errors that can occur when creating a [`Gamma`].
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub enum GammaError {
    /// The shape is NaN, zero or less than zero.
    ShapeInvalid,

    /// The rate is NaN, zero or less than zero.
    RateInvalid,

    /// The shape and rate are both infinite.
    ShapeAndRateInfinite,
}

impl core::fmt::Display for GammaError {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        match self {
            GammaError::ShapeInvalid => write!(f, "Shape is NaN zero, or less than zero."),
            GammaError::RateInvalid => write!(f, "Rate is NaN zero, or less than zero."),
            GammaError::ShapeAndRateInfinite => write!(f, "Shape and rate are infinite"),
        }
    }
}

impl core::error::Error for GammaError {}

impl Gamma {
    /// Constructs a new gamma distribution with a shape (α)
    /// of `shape` and a rate (β) of `rate`
    ///
    /// # Errors
    ///
    /// Returns an error if `shape` is 'NaN' or inf or `rate` is `NaN` or inf.
    /// Also returns an error if `shape <= 0.0` or `rate <= 0.0`
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::Gamma;
    ///
    /// let mut result = Gamma::new(3.0, 1.0);
    /// assert!(result.is_ok());
    ///
    /// result = Gamma::new(0.0, 0.0);
    /// assert!(result.is_err());
    /// ```
    pub fn new(shape: f64, rate: f64) -> Result<Gamma, GammaError> {
        if shape.is_nan() || shape <= 0.0 {
            return Err(GammaError::ShapeInvalid);
        }

        if rate.is_nan() || rate <= 0.0 {
            return Err(GammaError::RateInvalid);
        }

        if shape.is_infinite() && rate.is_infinite() {
            return Err(GammaError::ShapeAndRateInfinite);
        }

        Ok(Gamma { shape, rate })
    }

    /// Returns the shape (α) of the gamma distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::Gamma;
    ///
    /// let n = Gamma::new(3.0, 1.0).unwrap();
    /// assert_eq!(n.shape(), 3.0);
    /// ```
    pub fn shape(&self) -> f64 {
        self.shape
    }

    /// Returns the rate (β) of the gamma distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use statrs::distribution::Gamma;
    ///
    /// let n = Gamma::new(3.0, 1.0).unwrap();
    /// assert_eq!(n.rate(), 1.0);
    /// ```
    pub fn rate(&self) -> f64 {
        self.rate
    }
}

impl core::fmt::Display for Gamma {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Γ({}, {})", self.shape, self.rate)
    }
}

#[cfg(feature = "rand")]
#[cfg_attr(docsrs, doc(cfg(feature = "rand")))]
impl ::rand::distr::Distribution<f64> for Gamma {
    fn sample<R: ::rand::Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        sample_unchecked(rng, self.shape, self.rate)
    }
}

impl ContinuousCDF<f64, f64> for Gamma {
    /// Calculates the cumulative distribution function for the gamma
    /// distribution
    /// at `x`
    ///
    /// # Formula
    ///
    /// ```text
    /// (1 / Γ(α)) * γ(α, β * x)
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, `Γ` is the gamma function,
    /// and `γ` is the lower incomplete gamma function
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else if x == self.shape && self.rate.is_infinite() {
            1.0
        } else if self.rate.is_infinite() {
            0.0
        } else if x.is_infinite() {
            1.0
        } else {
            gamma::gamma_lr(self.shape, x * self.rate)
        }
    }

    /// Calculates the survival function for the gamma
    /// distribution at `x`
    ///
    /// # Formula
    ///
    /// ```text
    /// (1 / Γ(α)) * γ(α, β * x)
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, `Γ` is the gamma function,
    /// and `γ` is the upper incomplete gamma function
    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            1.0
        } else if x == self.shape && self.rate.is_infinite() {
            0.0
        } else if self.rate.is_infinite() {
            1.0
        } else if x.is_infinite() {
            0.0
        } else {
            gamma::gamma_ur(self.shape, x * self.rate)
        }
    }

    fn inverse_cdf(&self, p: f64) -> f64 {
        if !(0.0..=1.0).contains(&p) {
            panic!("default inverse_cdf implementation should be provided probability on [0,1]")
        }
        if p == 0.0 {
            return self.min();
        };
        if p == 1.0 {
            return self.max();
        };

        // Bracket the quantile so that `cdf(low) <= p <= cdf(high)`.
        let mut high = 2.0;
        let mut low = 1.0;
        while self.cdf(low) > p {
            low /= 2.0;
        }
        while self.cdf(high) < p {
            high *= 2.0;
        }

        // Safeguarded Newton–Raphson (cf. Numerical Recipes' `rtsafe`): keep the
        // bracket `[low, high]` as an invariant, taking a bisection step whenever a
        // Newton step is non-finite or would leave the bracket. Without this guard the
        // quantile of a shape < 1 distribution, which lies extremely close to 0, makes
        // the first Newton step overshoot below the support (where `pdf == 0`); the
        // iteration then diverges to NaN (#361, #373).
        const MAX_ITERATIONS: usize = 200;
        // Bisect at the geometric midpoint while the bracket is positive: the bracket can
        // span dozens of decades when the quantile is close to 0, and the arithmetic
        // midpoint would only shed one binary digit of that range per step (#485).
        let midpoint = |lo: f64, hi: f64| {
            if lo > 0.0 {
                lo.sqrt() * hi.sqrt() // no overflow/underflow of lo * hi
            } else {
                (lo + hi) / 2.0
            }
        };
        let mut x = midpoint(low, high);
        let mut prev_width = high - low;
        for _ in 0..MAX_ITERATIONS {
            let value = self.cdf(x);
            if value >= p {
                high = x;
            } else {
                low = x;
            }
            let mut next = x - (value - p) / self.pdf(x);
            // Fall back to bisection when the Newton step leaves the bracket or the bracket
            // is not shrinking fast enough (deep in a tail, Newton on the raw cdf can creep
            // by tiny steps); this guarantees convergence within the iteration budget.
            let width = high - low;
            if !next.is_finite() || next <= low || next >= high || width > 0.5 * prev_width {
                next = midpoint(low, high);
            }
            prev_width = width;
            // Purely relative stopping test: `prec::convergence` also accepts an absolute
            // difference below `DEFAULT_EPS` (1e-9), which stops the iteration near 2^-30
            // for quantiles much closer to 0 (#485).
            let converged = prec::relative_eq!(x, next, epsilon = 0.0);
            x = next;
            if converged {
                break;
            }
        }

        x
    }
}

impl Min<f64> for Gamma {
    /// Returns the minimum value in the domain of the
    /// gamma distribution representable by a double precision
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

impl Max<f64> for Gamma {
    /// Returns the maximum value in the domain of the
    /// gamma distribution representable by a double precision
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

impl Distribution<f64> for Gamma {
    /// Returns the mean of the gamma distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// α / β
    /// ```
    ///
    /// where `α` is the shape and `β` is the rate
    fn mean(&self) -> Option<f64> {
        Some(self.shape / self.rate)
    }

    /// Returns the variance of the gamma distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// α / β^2
    /// ```
    ///
    /// where `α` is the shape and `β` is the rate
    fn variance(&self) -> Option<f64> {
        Some(self.shape / (self.rate * self.rate))
    }

    /// Returns the entropy of the gamma distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// α - ln(β) + ln(Γ(α)) + (1 - α) * ψ(α)
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, `Γ` is the gamma function,
    /// and `ψ` is the digamma function
    fn entropy(&self) -> Option<f64> {
        let entr = self.shape - self.rate.ln()
            + gamma::ln_gamma(self.shape)
            + (1.0 - self.shape) * gamma::digamma(self.shape);
        Some(entr)
    }

    /// Returns the skewness of the gamma distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// 2 / sqrt(α)
    /// ```
    ///
    /// where `α` is the shape
    fn skewness(&self) -> Option<f64> {
        Some(2.0 / self.shape.sqrt())
    }
}

impl Mode<Option<f64>> for Gamma {
    /// Returns the mode for the gamma distribution
    ///
    /// # Formula
    ///
    /// ```text
    /// (α - 1) / β, where α≥1
    /// ```
    ///
    /// where `α` is the shape and `β` is the rate
    fn mode(&self) -> Option<f64> {
        if self.shape < 1.0 {
            None
        } else {
            Some((self.shape - 1.0) / self.rate)
        }
    }
}

impl Continuous<f64, f64> for Gamma {
    /// Calculates the probability density function for the gamma distribution
    /// at `x`
    ///
    /// # Remarks
    ///
    /// Returns `NAN` if any of `shape` or `rate` are `f64::INFINITY`
    /// or if `x` is `f64::INFINITY`
    ///
    /// # Formula
    ///
    /// ```text
    /// (β^α / Γ(α)) * x^(α - 1) * e^(-β * x)
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, and `Γ` is the gamma function
    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else if self.shape == 1.0 {
            self.rate * (-self.rate * x).exp()
        } else if x.is_infinite() {
            0.0
        } else {
            self.ln_pdf(x).exp()
        }
    }

    /// Calculates the log probability density function for the gamma
    /// distribution
    /// at `x`
    ///
    /// # Remarks
    ///
    /// Returns `NAN` if any of `shape` or `rate` are `f64::INFINITY`
    /// or if `x` is `f64::INFINITY`
    ///
    /// # Formula
    ///
    /// ```text
    /// ln((β^α / Γ(α)) * x^(α - 1) * e ^(-β * x))
    /// ```
    ///
    /// where `α` is the shape, `β` is the rate, and `Γ` is the gamma function
    fn ln_pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            f64::NEG_INFINITY
        } else if self.shape == 1.0 {
            self.rate.ln() - self.rate * x
        } else if x == 0.0 {
            if self.rate.is_infinite() {
                f64::NAN
            } else if self.shape < 1.0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            }
        } else if x.is_infinite() {
            f64::NEG_INFINITY
        } else if self.rate.is_infinite() {
            f64::NAN
        } else {
            let (m1, e1) = prec::frexp(self.rate);
            let (m2, e2) = prec::frexp(x);
            let ln_product = (m1 * m2).ln() + (e1 + e2) as f64 * core::f64::consts::LN_2;
            (self.shape - 1.0) * ln_product + self.rate.ln()
                - self.rate * x
                - gamma::ln_gamma(self.shape)
        }
    }
}

/// Samples from a gamma distribution with a shape of `shape` and a
/// rate of `rate` using `rng` as the source of randomness. Implementation from:
///
/// _"A Simple Method for Generating Gamma Variables"_ - Marsaglia & Tsang
///
/// ACM Transactions on Mathematical Software, Vol. 26, No. 3, September 2000,
/// Pages 363-372
#[cfg(feature = "rand")]
#[cfg_attr(docsrs, doc(cfg(feature = "rand")))]
pub fn sample_unchecked<R: ::rand::Rng + ?Sized>(rng: &mut R, shape: f64, rate: f64) -> f64 {
    let mut a = shape;
    let mut afix = 1.0;
    if shape < 1.0 {
        a = shape + 1.0;
        afix = ::rand::RngExt::random::<f64>(rng).powf(1.0 / shape);
    }

    let d = a - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let mut x;
        let mut v;
        loop {
            x = super::normal::sample_unchecked(rng, 0.0, 1.0);
            v = 1.0 + c * x;
            if v > 0.0 {
                break;
            };
        }

        v = v * v * v;
        x = x * x;
        let u: f64 = ::rand::RngExt::random(rng);
        if u < 1.0 - 0.0331 * x * x || u.ln() < 0.5 * x + d * (1.0 - v + v.ln()) {
            return afix * d * v / rate;
        }
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::distribution::internal::density_util;
    use crate::distribution::internal::testing_boiler;
    use crate::distribution::{ChiSquared, Erlang};

    testing_boiler!(shape: f64, rate: f64; Gamma; GammaError);

    #[test]
    fn test_create() {
        let valid = [
            (1.0, 0.1),
            (1.0, 1.0),
            (10.0, 10.0),
            (10.0, 1.0),
            (10.0, f64::INFINITY),
        ];

        for (s, r) in valid {
            create_ok(s, r);
        }
    }

    #[test]
    fn test_bad_create() {
        let invalid = [
            (0.0, 0.0, GammaError::ShapeInvalid),
            (1.0, f64::NAN, GammaError::RateInvalid),
            (1.0, -1.0, GammaError::RateInvalid),
            (-1.0, 1.0, GammaError::ShapeInvalid),
            (-1.0, -1.0, GammaError::ShapeInvalid),
            (-1.0, f64::NAN, GammaError::ShapeInvalid),
            (
                f64::INFINITY,
                f64::INFINITY,
                GammaError::ShapeAndRateInfinite,
            ),
        ];
        for (s, r, err) in invalid {
            test_create_err(s, r, err);
        }
    }

    #[test]
    fn test_mean() {
        let f = |x: Gamma| x.mean().unwrap();
        let test = [
            ((1.0, 0.1), 10.0),
            ((1.0, 1.0), 1.0),
            ((10.0, 10.0), 1.0),
            ((10.0, 1.0), 10.0),
            ((10.0, f64::INFINITY), 0.0),
        ];
        for ((s, r), res) in test {
            test_relative(s, r, res, f);
        }
    }

    #[test]
    fn test_variance() {
        let f = |x: Gamma| x.variance().unwrap();
        let test = [
            ((1.0, 0.1), 100.0),
            ((1.0, 1.0), 1.0),
            ((10.0, 10.0), 0.1),
            ((10.0, 1.0), 10.0),
            ((10.0, f64::INFINITY), 0.0),
        ];
        for ((s, r), res) in test {
            test_relative(s, r, res, f);
        }
    }

    #[test]
    fn test_entropy() {
        let f = |x: Gamma| x.entropy().unwrap();
        let test = [
            ((1.0, 0.1), 3.302585092994045628506840223),
            ((1.0, 1.0), 1.0),
            ((10.0, 10.0), 0.2334690854869339583626209),
            ((10.0, 1.0), 2.53605417848097964238061239),
            ((10.0, f64::INFINITY), f64::NEG_INFINITY),
        ];
        for ((s, r), res) in test {
            test_relative(s, r, res, f);
        }
    }

    #[test]
    fn test_skewness() {
        let f = |x: Gamma| x.skewness().unwrap();
        let test = [
            ((1.0, 0.1), 2.0),
            ((1.0, 1.0), 2.0),
            ((10.0, 10.0), 0.6324555320336758663997787),
            ((10.0, 1.0), 0.63245553203367586639977870),
            ((10.0, f64::INFINITY), 0.6324555320336758),
        ];
        for ((s, r), res) in test {
            test_relative(s, r, res, f);
        }
    }

    #[test]
    fn test_mode() {
        let f = |x: Gamma| x.mode().unwrap();
        let test = [((1.0, 0.1), 0.0), ((1.0, 1.0), 0.0)];
        for &((s, r), res) in test.iter() {
            test_absolute(s, r, res, 10e-6, f);
        }
        let test = [
            ((10.0, 10.0), 0.9),
            ((10.0, 1.0), 9.0),
            ((10.0, f64::INFINITY), 0.0),
        ];
        for ((s, r), res) in test {
            test_relative(s, r, res, f);
        }
    }

    #[test]
    fn test_min_max() {
        let f = |x: Gamma| x.min();
        let test = [
            ((1.0, 0.1), 0.0),
            ((1.0, 1.0), 0.0),
            ((10.0, 10.0), 0.0),
            ((10.0, 1.0), 0.0),
            ((10.0, f64::INFINITY), 0.0),
        ];
        for ((s, r), res) in test {
            test_relative(s, r, res, f);
        }
        let f = |x: Gamma| x.max();
        let test = [
            ((1.0, 0.1), f64::INFINITY),
            ((1.0, 1.0), f64::INFINITY),
            ((10.0, 10.0), f64::INFINITY),
            ((10.0, 1.0), f64::INFINITY),
            ((10.0, f64::INFINITY), f64::INFINITY),
        ];
        for ((s, r), res) in test {
            test_relative(s, r, res, f);
        }
    }

    #[test]
    fn test_pdf() {
        let f = |arg: f64| move |x: Gamma| x.pdf(arg);
        let test = [
            ((1.0, 0.1), 1.0, 0.090483741803595961836995),
            ((1.0, 0.1), 10.0, 0.036787944117144234201693),
            ((1.0, 1.0), 1.0, 0.367879441171442321595523),
            ((1.0, 1.0), 10.0, 0.000045399929762484851535),
            ((10.0, 10.0), 1.0, 1.251100357211332989847649),
            ((10.0, 10.0), 10.0, 1.025153212086870580621609e-30),
            ((10.0, 1.0), 1.0, 0.000001013777119630297402),
            ((10.0, 1.0), 10.0, 0.125110035721133298984764),
        ];
        for ((s, r), x, res) in test {
            test_relative(s, r, res, f(x));
        }
        // TODO: test special
        // test_is_nan((10.0, f64::INFINITY), pdf(1.0)); // is this really the behavior we want?
        // TODO: test special
        // (10.0, f64::INFINITY, f64::INFINITY, 0.0, pdf(f64::INFINITY)),];
    }

    #[test]
    fn test_pdf_with_underflowing_rate_power() {
        let expected = 4.455666577035095e-7;
        test_absolute(80.0, 1e-5, expected, expected * 2e-13, |dist| dist.pdf(8e6));
    }

    #[test]
    fn test_pdf_ln_pdf_near_unit_rate_x_product() {
        // `rate` and `x` differ by many orders of magnitude while their product
        // stays near 1.0. Computing `ln(rate) + ln(x)` directly, even with a
        // two-sum compensation, loses accuracy here because each term is
        // individually huge and they nearly cancel. Reference values are from
        // mpmath at 60 digits of precision.
        let cases = [
            (
                10.0,
                9124.13416510371,
                0.00020282465462814574,
                0.0058375360020384311786,
                1.0058546076178841054,
            ),
            (
                10.0,
                147313129.0117983,
                3.6626428448745405e-9,
                -0.086400524503597070522,
                0.91722678583654005927,
            ),
            (
                10.0,
                218565082552.56137,
                1.0763838473319353e-12,
                0.04968343200871080629,
                1.0509383502679062755,
            ),
        ];
        for (shape, rate, x, expected_ln_pdf, expected_pdf) in cases {
            test_absolute(shape, rate, expected_ln_pdf, 1.5e-14, |dist| dist.ln_pdf(x));
            test_absolute(shape, rate, expected_pdf, 1.5e-14, |dist| dist.pdf(x));
        }
    }

    #[test]
    fn test_pdf_at_zero() {
        test_relative(1.0, 0.1, 0.1, |x| x.pdf(0.0));
        test_relative(1.0, 0.1, 0.1f64.ln(), |x| x.ln_pdf(0.0));
    }

    #[test]
    fn test_pdf_at_zero_for_shape_near_one() {
        test_exact(1.0 + 5e-10, 1.0, 0.0, |dist| dist.pdf(0.0));
        test_exact(1.0 + 5e-10, 1.0, f64::NEG_INFINITY, |dist| dist.ln_pdf(0.0));
        test_exact(1.0 - 5e-10, 1.0, f64::INFINITY, |dist| dist.pdf(0.0));
        test_exact(1.0 - 5e-10, 1.0, f64::INFINITY, |dist| dist.ln_pdf(0.0));
    }

    #[test]
    fn test_pdf_at_zero_with_infinite_shape() {
        test_exact(f64::INFINITY, 1.0, 0.0, |dist| dist.pdf(0.0));
        test_exact(f64::INFINITY, 1.0, f64::NEG_INFINITY, |dist| dist.ln_pdf(0.0));
    }

    #[test]
    fn test_pdf_at_zero_with_infinite_rate() {
        test_is_nan(0.5, f64::INFINITY, |dist| dist.pdf(0.0));
        test_is_nan(0.5, f64::INFINITY, |dist| dist.ln_pdf(0.0));
        test_is_nan(2.0, f64::INFINITY, |dist| dist.pdf(0.0));
        test_is_nan(2.0, f64::INFINITY, |dist| dist.ln_pdf(0.0));
        test_is_nan(1.0, f64::INFINITY, |dist| dist.pdf(0.0));
        test_is_nan(1.0, f64::INFINITY, |dist| dist.ln_pdf(0.0));
    }

    #[test]
    fn test_pdf_with_infinite_rate() {
        test_is_nan(2.0, f64::INFINITY, |dist| dist.pdf(1.0));
        test_is_nan(2.0, f64::INFINITY, |dist| dist.ln_pdf(1.0));
    }

    #[test]
    fn test_ln_pdf() {
        let f = |arg: f64| move |x: Gamma| x.ln_pdf(arg);
        let test = [
            ((1.0, 0.1), 1.0, -2.40258509299404563405795),
            ((1.0, 0.1), 10.0, -3.30258509299404562850684),
            ((1.0, 1.0), 1.0, -1.0),
            ((1.0, 1.0), 10.0, -10.0),
            ((10.0, 10.0), 1.0, 0.224023449858987228972196),
            ((10.0, 10.0), 10.0, -69.0527107131946016148658),
            ((10.0, 1.0), 1.0, -13.8018274800814696112077),
            ((10.0, 1.0), 10.0, -2.07856164313505845504579),
            ((10.0, f64::INFINITY), f64::INFINITY, f64::NEG_INFINITY),
        ];
        for ((s, r), x, res) in test {
            test_relative(s, r, res, f(x));
        }
        // TODO: test special
        // test_is_nan((10.0, f64::INFINITY), f(1.0)); // is this really the behavior we want?
    }

    #[test]
    fn test_cdf() {
        let f = |arg: f64| move |x: Gamma| x.cdf(arg);
        let test = [
            ((1.0, 0.1), 1.0, 0.095162581964040431858607),
            ((1.0, 0.1), 10.0, 0.632120558828557678404476),
            ((1.0, 1.0), 1.0, 0.632120558828557678404476),
            ((1.0, 1.0), 10.0, 0.999954600070237515148464),
            ((10.0, 10.0), 1.0, 0.542070285528147791685835),
            ((10.0, 10.0), 10.0, 0.999999999999999999999999),
            ((10.0, 1.0), 1.0, 0.000000111425478338720677),
            ((10.0, 1.0), 10.0, 0.542070285528147791685835),
            ((10.0, f64::INFINITY), 1.0, 0.0),
            ((10.0, f64::INFINITY), 10.0, 1.0),
        ];
        for ((s, r), x, res) in test {
            test_relative(s, r, res, f(x));
        }
    }

    #[test]
    fn test_cdf_at_zero() {
        test_relative(1.0, 0.1, 0.0, |x| x.cdf(0.0));
    }

    #[test]
    fn test_infinite_rate_special_point_is_exact() {
        let dist = create_ok(10.0, f64::INFINITY);
        assert_eq!(dist.cdf(10.0 - 5e-10), 0.0);
        assert_eq!(dist.sf(10.0 - 5e-10), 1.0);
    }

    #[test]
    fn test_cdf_inverse_identity() {
        let f = |p: f64| move |g: Gamma| g.cdf(g.inverse_cdf(p));
        let params = [
            (1.0, 0.1),
            (1.0, 1.0),
            (10.0, 10.0),
            (10.0, 1.0),
            (100.0, 200.0),
        ];

        for (s, r) in params {
            for n in -5..0 {
                let p = 10.0f64.powi(n);
                test_relative(s, r, p, f(p));
            }
        }

        // test case from issue #200
        {
            let x = 20.5567;
            let f = |x: f64| move |g: Gamma| g.inverse_cdf(g.cdf(x));
            test_relative(3.0, 0.5, x, f(x))
        }
    }

    #[test]
    fn test_inverse_cdf_shape_below_one_is_finite() {
        // Regression for #361 / #373: for shape < 1 the quantile lies extremely close to
        // 0, and the post-bisection Newton step used to overshoot below the support (where
        // pdf == 0), diverging to NaN. Every quantile must now be finite and non-negative.
        let shapes = [0.01, 0.05, 0.1, 0.18, 0.3, 0.5, 0.8];
        let ps = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.9, 0.999];
        for shape in shapes {
            let g = create_ok(shape, 1.0);
            for p in ps {
                let q = g.inverse_cdf(p);
                assert!(q.is_finite() && q >= 0.0, "Gamma({shape}, 1).inverse_cdf({p}) = {q}");
            }
        }
    }

    #[test]
    fn test_inverse_cdf_small_shape_reference() {
        // Quantiles for shape < 1 checked against scipy.stats / mpmath (dps=60);
        // statrs Gamma(shape, rate) == scipy.gamma(a=shape, scale=1/rate).
        let cases = [
            (0.5,  1.0,  0.01,  7.8543928954850992e-5),
            (0.5,  2.0,  0.01,  3.9271964477425496e-5),
            (0.3,  1.0,  0.05,  3.2110346997229618e-5),
            (0.8,  1.0,  0.001, 1.6272343118918608e-4),
            (0.1,  1.0,  0.5,   5.9339110446022617e-4),
            (0.5,  0.5,  0.1,   1.5790774093431227e-2),
            (0.18, 0.18, 0.25,  1.6167198019416187e-3),
        ];
        for (shape, rate, p, expected) in cases {
            test_absolute(shape, rate, expected, expected * 1e-10, move |g: Gamma| g.inverse_cdf(p));
        }
    }

    #[test]
    fn test_inverse_cdf_round_trip_and_monotone() {
        // cdf(inverse_cdf(p)) == p and inverse_cdf strictly increasing in p, across shapes
        // spanning the previously-broken region.
        for shape in [0.3, 0.5, 0.8, 1.0, 2.5, 10.0] {
            for rate in [0.5, 1.0, 2.0] {
                let g = create_ok(shape, rate);
                let mut prev = f64::NEG_INFINITY;
                for p in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9] {
                    let q = g.inverse_cdf(p);
                    assert!(q > prev, "not increasing: Gamma({shape}, {rate}) p={p} q={q} prev={prev}");
                    prev = q;
                    prec::assert_abs_diff_eq!(g.cdf(q), p, epsilon = 1e-8);
                }
            }
        }
    }

    #[test]
    fn test_inverse_cdf_tiny_quantile() {
        // Regression for #485: the Newton loop used to stop near 2^-30 because the
        // convergence test also accepted an absolute difference below 1e-9.
        // Gamma(1, 1) is Exp(1), so the reference is -ln(1 - p) (mpmath, dps=60).
        let q = create_ok(1.0, 1.0).inverse_cdf(1e-30);
        prec::assert_relative_eq!(q, 1.0e-30, epsilon = 0.0, max_relative = 1e-12);
    }

    #[test]
    fn test_inverse_cdf_huge_scale_midpoint_does_not_overflow() {
        // The geometric midpoint must not form lo * hi: with rate 2^-800 the bracket reaches
        // [2^400, 2^800], whose product overflows. Exp(rate) median is ln(2) / rate.
        let rate = 2.0_f64.powi(-800);
        let q = create_ok(1.0, rate).inverse_cdf(0.5);
        prec::assert_relative_eq!(q, core::f64::consts::LN_2 / rate, epsilon = 0.0, max_relative = 1e-12);
    }

    #[test]
    fn test_chi_squared_and_erlang_inverse_cdf() {
        // ChiSquared(k) = Gamma(k/2, 1/2) and Erlang(k, r) = Gamma(k, r) delegate to this
        // solver; df < 2 gives shape < 1 (the #361 report) and huge df stresses the upper
        // tail. All must be finite; spot-check the values against scipy.stats.
        for df in [0.5, 1.0, 1.5, 2.0, 3.0] {
            let c = ChiSquared::new(df).unwrap();
            for p in [1e-6, 1e-3, 0.01, 0.5, 0.99] {
                assert!(c.inverse_cdf(p).is_finite(), "ChiSquared({df}).inverse_cdf({p})");
            }
        }
        // exact #361 report: large df, upper tail, previously NaN
        assert!(ChiSquared::new(129757.0).unwrap().inverse_cdf(0.995).is_finite());

        let c1 = ChiSquared::new(1.0).unwrap();
        prec::assert_abs_diff_eq!(c1.inverse_cdf(0.01), 1.5708785790970198e-4, epsilon = 1e-13);
        prec::assert_abs_diff_eq!(c1.inverse_cdf(0.5), 0.45493642311957275, epsilon = 1e-11);

        let e = Erlang::new(2, 1.0).unwrap();
        prec::assert_abs_diff_eq!(e.inverse_cdf(0.1), 0.53181160838961204, epsilon = 1e-11);
        prec::assert_abs_diff_eq!(e.inverse_cdf(0.5), 1.6783469900166607, epsilon = 1e-11);
    }

    #[test]
    fn test_sf() {
        let f = |arg: f64| move |x: Gamma| x.sf(arg);
        let test = [
            ((1.0, 0.1), 1.0, 0.9048374180359595),
            ((1.0, 0.1), 10.0, 0.3678794411714419),
            ((1.0, 1.0), 1.0, 0.3678794411714419),
            ((1.0, 1.0), 10.0, 4.539992976249074e-5),
            ((10.0, 10.0), 1.0, 0.4579297144718528),
            ((10.0, 10.0), 10.0, 1.1253473960842808e-31),
            ((10.0, 1.0), 1.0, 0.9999998885745217),
            ((10.0, 1.0), 10.0, 0.4579297144718528),
            ((10.0, f64::INFINITY), 1.0, 1.0),
            ((10.0, f64::INFINITY), 10.0, 0.0),
        ];
        for ((s, r), x, res) in test {
            test_relative(s, r, res, f(x));
        }
    }

    #[test]
    fn test_sf_at_zero() {
        test_relative(1.0, 0.1, 1.0, |x| x.sf(0.0));
    }

    #[test]
    fn test_continuous() {
        density_util::check_continuous_distribution(&create_ok(1.0, 0.5), 0.0, 20.0);
        density_util::check_continuous_distribution(&create_ok(9.0, 2.0), 0.0, 20.0);
    }
}
