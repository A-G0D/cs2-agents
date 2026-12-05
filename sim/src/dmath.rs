//! Deterministic f64 maths built only from + - * /, sqrt, comparisons, `as` casts and
//! bit tricks. std's transcendental functions come from different code on native and
//! wasm, so every run-time call in the game goes through these instead.

const LN2: f64 = 0.6931471805599453;
const LN2_HI: f64 = 6.93147180369123816490e-01; // fdlibm split: LN2_HI has trailing zero bits
const LN2_LO: f64 = 1.90821492927058770002e-10;
const LOG2E: f64 = 1.4426950408889634;
const PI: f64 = 3.141592653589793;
const PI_2: f64 = 1.5707963267948966;
const PI_4: f64 = 0.7853981633974483;
const TAN_PI_8: f64 = 0.41421356237309503; // sqrt(2) - 1
const SQRT2: f64 = 1.4142135623730951;
const TWO_OVER_PI: f64 = 0.6366197723675814;
const PIO2_1: f64 = 1.57079632673412561417; // fdlibm: pi/2 with 33 bits, so k * PIO2_1 is exact
const PIO2_1T: f64 = 6.07710050650619224932e-11; // pi/2 - PIO2_1

fn floor(x: f64) -> f64 {
    let i = x as i64;
    let f = i as f64;
    if f > x { f - 1.0 } else { f }
}

fn pow2(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52) // valid for k in -1022..=1023
}

/// Natural log. NaN for x < 0, -inf for 0.
pub fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let (x, adj) = if x < f64::MIN_POSITIVE { (x * 18014398509481984.0, -54) } else { (x, 0) };
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023 + adj;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52)); // in [1, 2)
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    // ln m = 2 atanh(s), s = (m-1)/(m+1), |s| <= 0.1716
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut term = s;
    let mut sum = 0.0;
    for n in 0..40 {
        sum += term / (2 * n + 1) as f64;
        term *= s2;
    }
    e as f64 * LN2 + 2.0 * sum
}

/// e^x. Saturates to inf above 709 and to 0 below -745.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -745.0 {
        return 0.0;
    }
    let k = floor(x * LOG2E + 0.5);
    let r = (x - k * LN2_HI) - k * LN2_LO; // |r| <= 0.35
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=24 {
        term *= r / n as f64;
        sum += term;
    }
    let ki = k as i64;
    let a = ki / 2;
    sum * pow2(a) * pow2(ki - a)
}

/// Reduces x to r in [-pi/4, pi/4] (approximately) and quadrant k mod 4. Accurate for |x| up to about 1e6.
fn reduce(x: f64) -> (f64, i64) {
    let k = floor(x * TWO_OVER_PI + 0.5);
    let r = (x - k * PIO2_1) - k * PIO2_1T;
    (r, k as i64)
}

fn sin_series(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    for n in 1..=14 {
        term *= -r2 / ((2 * n) * (2 * n + 1)) as f64;
        sum += term;
    }
    sum
}

fn cos_series(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=14 {
        term *= -r2 / ((2 * n - 1) * (2 * n)) as f64;
        sum += term;
    }
    sum
}

/// Sine (radians).
pub fn sin(x: f64) -> f64 {
    let (r, k) = reduce(x);
    match k.rem_euclid(4) {
        0 => sin_series(r),
        1 => cos_series(r),
        2 => -sin_series(r),
        _ => -cos_series(r),
    }
}

/// Cosine (radians).
pub fn cos(x: f64) -> f64 {
    let (r, k) = reduce(x);
    match k.rem_euclid(4) {
        0 => cos_series(r),
        1 => -sin_series(r),
        2 => -cos_series(r),
        _ => sin_series(r),
    }
}

/// Series for atan(u), |u| <= tan(pi/8).
fn atan_small(u: f64) -> f64 {
    let u2 = u * u;
    let mut term = u;
    let mut sum = 0.0;
    for n in 0..30 {
        sum += term / (2 * n + 1) as f64;
        term *= -u2;
    }
    sum
}

/// Arctangent (radians).
pub fn atan(t: f64) -> f64 {
    if t.is_nan() {
        return t;
    }
    let sign = if t < 0.0 { -1.0 } else { 1.0 };
    let a = t.abs();
    let inverted = a > 1.0;
    let a = if inverted { 1.0 / a } else { a };
    let inner = if a > TAN_PI_8 {
        PI_4 + atan_small((a - 1.0) / (a + 1.0))
    } else {
        atan_small(a)
    };
    let v = if inverted { PI_2 - inner } else { inner };
    sign * v
}

/// Two-argument arctangent (radians), same conventions as f64::atan2 except that atan2(-0, x) is +0.
pub fn atan2(y: f64, x: f64) -> f64 {
    if x == 0.0 {
        if y == 0.0 {
            return 0.0;
        }
        return if y > 0.0 { PI_2 } else { -PI_2 };
    }
    let a = atan(y / x);
    if x > 0.0 {
        a
    } else if y >= 0.0 {
        a + PI
    } else {
        a - PI
    }
}

/// Arcsine (radians). NaN outside [-1, 1].
pub fn asin(x: f64) -> f64 {
    if !(x.abs() <= 1.0) {
        return f64::NAN;
    }
    atan2(x, ((1.0 - x) * (1.0 + x)).sqrt())
}

/// sqrt(x^2 + y^2) without overflow protection (inputs are game-scale).
pub fn hypot(x: f64, y: f64) -> f64 {
    (x * x + y * y).sqrt()
}

/// Integer power by binary exponentiation (only multiplies and one divide for negative n).
pub fn powi(x: f64, n: i32) -> f64 {
    let mut r = 1.0;
    let mut b = x;
    let mut e = n.unsigned_abs();
    while e > 0 {
        if e & 1 == 1 {
            r *= b;
        }
        b *= b;
        e >>= 1;
    }
    if n < 0 { 1.0 / r } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(got: f64, want: f64) -> f64 {
        (got - want).abs() / want.abs().max(1.0)
    }

    #[test]
    fn dmath_agrees_with_std() {
        let mut ln_e = 0.0f64;
        let mut exp_e = 0.0f64;
        let mut sin_e = 0.0f64;
        let mut cos_e = 0.0f64;
        let mut asin_e = 0.0f64;
        let mut atan2_e = 0.0f64;
        for i in 0..=20000 {
            let x = 1e-7 * (1e12f64).powf(i as f64 / 20000.0);
            ln_e = ln_e.max(err(ln(x), x.ln()));
        }
        for i in 0..=20000 {
            let x = -40.0 + 80.0 * i as f64 / 20000.0;
            exp_e = exp_e.max(err(exp(x), x.exp()));
        }
        for i in 0..=40000 {
            let x = -20.0 + 40.0 * i as f64 / 40000.0;
            sin_e = sin_e.max(err(sin(x), x.sin()));
            cos_e = cos_e.max(err(cos(x), x.cos()));
        }
        for i in 0..=20000 {
            let x = (-1.0 + 2.0 * i as f64 / 20000.0).clamp(-1.0, 1.0);
            asin_e = asin_e.max(err(asin(x), x.asin()));
        }
        for i in 0..=200 {
            for j in 0..=200 {
                let x = -3000.0 + 30.0 * i as f64;
                let y = -3000.0 + 30.0 * j as f64;
                atan2_e = atan2_e.max(err(atan2(y, x), y.atan2(x)));
            }
        }
        for (name, e) in [("ln", ln_e), ("exp", exp_e), ("sin", sin_e), ("cos", cos_e), ("asin", asin_e), ("atan2", atan2_e)] {
            println!("dmath worst error {name}: {e:e}");
            assert!(e <= 1e-12, "{name} worst error {e:e}");
        }
    }
}
