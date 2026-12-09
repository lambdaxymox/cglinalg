use approx_cmp::assert_relative_eq;
use cglinalg_core::Complex;

use core::f64;

const _0_I_0: Complex<f64> = Complex::new(0_f64, 0_f64);
const _1_I_0: Complex<f64> = Complex::new(1_f64, 0_f64);
const _0_I_1: Complex<f64> = Complex::new(0_f64, 1_f64);
const _NEG1_I_0: Complex<f64> = Complex::new(-1_f64, 0_f64);
const _0_I_NEG1: Complex<f64> = Complex::new(0_f64, -1_f64);

const _0_I_FRAC_PI_8: Complex<f64> = Complex::new(0_f64, f64::consts::FRAC_PI_8);
const _0_I_FRAC_PI_6: Complex<f64> = Complex::new(0_f64, f64::consts::FRAC_PI_6);
const _0_I_FRAC_PI_4: Complex<f64> = Complex::new(0_f64, f64::consts::FRAC_PI_4);
const _0_I_FRAC_PI_3: Complex<f64> = Complex::new(0_f64, f64::consts::FRAC_PI_3);
const _0_I_FRAC_PI_2: Complex<f64> = Complex::new(0_f64, f64::consts::FRAC_PI_2);
const _0_I_PI: Complex<f64> = Complex::new(0_f64, f64::consts::PI);
const _0_I_2_PI: Complex<f64> = Complex::new(0_f64, 2_f64 * f64::consts::PI);

const _FRAC_PI_8_I_0: Complex<f64> = Complex::new(f64::consts::FRAC_PI_8, 0_f64);
const _FRAC_PI_6_I_0: Complex<f64> = Complex::new(f64::consts::FRAC_PI_6, 0_f64);
const _FRAC_PI_4_I_0: Complex<f64> = Complex::new(f64::consts::FRAC_PI_4, 0_f64);
const _FRAC_PI_3_I_0: Complex<f64> = Complex::new(f64::consts::FRAC_PI_3, 0_f64);
const _FRAC_PI_2_I_0: Complex<f64> = Complex::new(f64::consts::FRAC_PI_2, 0_f64);
const _PI_I_0: Complex<f64> = Complex::new(f64::consts::PI, 0_f64);
const _2_PI_I_0: Complex<f64> = Complex::new(2_f64 * f64::consts::PI, 0_f64);

const _INF_I_INF: Complex<f64> = Complex::new(<f64>::INFINITY, <f64>::INFINITY);

#[rustfmt::skip]
#[test]
fn test_complex_cosh() {
    assert_relative_eq!(Complex::cosh(_0_I_0),    _1_I_0,                                     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_1_I_0),    Complex::new(1.54308063481524_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_1),    Complex::new(0.540302305868140_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_NEG1_I_0), Complex::new(1.54308063481524_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_NEG1), Complex::new(0.540302305868140_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::cosh(_0_I_FRAC_PI_8), Complex::new(0.923879532511287_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_FRAC_PI_6), Complex::new(0.866025403784439_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_FRAC_PI_4), Complex::new(0.707106781186548_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_FRAC_PI_3), Complex::new(0.500000000000000_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_FRAC_PI_2), Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_PI),        Complex::new(-1_f64, 0_f64),                abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_0_I_2_PI),      Complex::new(1_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::cosh(_FRAC_PI_8_I_0), Complex::new(1.07810228857284_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_FRAC_PI_6_I_0), Complex::new(1.14023832107643_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_FRAC_PI_4_I_0), Complex::new(1.32460908925201_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_FRAC_PI_3_I_0), Complex::new(1.60028685770239_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_FRAC_PI_2_I_0), Complex::new(2.50917847865806_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_PI_I_0),        Complex::new(11.5919532755215_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cosh(_2_PI_I_0),      Complex::new(267.746761483748_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_cosh_special_values() {
    assert_eq!(Complex::cosh(Complex::new(0_f64, 0_f64)), Complex::new(1_f64, 0_f64));

    let z_nan0 = Complex::cosh(Complex::new(0_f64, <f64>::INFINITY));
    assert!(z_nan0.real().is_nan());
    assert_eq!(z_nan0.imaginary(), 0_f64);

    let z_nan1 = Complex::cosh(Complex::new(0_f64, <f64>::NAN));
    assert!(z_nan1.real().is_nan());
    assert_eq!(z_nan1.imaginary(), 0_f64);

    let z_nan2 = Complex::cosh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::INFINITY));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::cosh(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    let z_nan4 = Complex::cosh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::cosh(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    assert_eq!(
        Complex::cosh(Complex::new(<f64>::INFINITY, 0_f64)),
        Complex::new(<f64>::INFINITY, 0_f64)
    );
    assert_eq!(
        Complex::cosh(Complex::new(<f64>::INFINITY, -<f64>::MIN_POSITIVE)),
        Complex::new(<f64>::INFINITY, -<f64>::INFINITY)
    );
    assert_eq!(
        Complex::cosh(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(<f64>::INFINITY, <f64>::INFINITY)
    );

    let z_nan6 = Complex::cosh(Complex::new(<f64>::INFINITY, <f64>::INFINITY));
    assert!(z_nan6.real().is_infinite());
    assert!(z_nan6.imaginary().is_nan());

    let z_nan7 = Complex::cosh(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan7.real().is_infinite());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan7 = Complex::cosh(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan7.real().is_nan());
    assert_eq!(z_nan7.imaginary(), 0_f64);

    let z_nan8 = Complex::cosh(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan8.real().is_nan());
    assert!(z_nan8.imaginary().is_nan());

    let z_nan9 = Complex::cosh(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan9.real().is_nan());
    assert!(z_nan9.imaginary().is_nan());

    let z_nan10 = Complex::cosh(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan10.is_nan());
    assert!(z_nan10.is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_acosh() {
    assert_relative_eq!(Complex::acosh(_0_I_0),    Complex::new(0_f64, f64::consts::FRAC_PI_2),                abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(_1_I_0),    Complex::new(0_f64, 0_f64),                                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(_0_I_1),    Complex::new(0.881373587019543_f64, 1.57079632679490_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(_NEG1_I_0), Complex::new(0_f64, f64::consts::PI),                       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(_0_I_NEG1), Complex::new(0.881373587019543_f64, -1.57079632679490_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::acosh(Complex::new(0.923879532511287_f64, 0_f64)), _0_I_FRAC_PI_8, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(0.866025403784439_f64, 0_f64)), _0_I_FRAC_PI_6, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(0.707106781186548_f64, 0_f64)), _0_I_FRAC_PI_4, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(0.500000000000000_f64, 0_f64)), _0_I_FRAC_PI_3, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(0_f64, 0_f64)),                 _0_I_FRAC_PI_2, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(-1_f64, 0_f64)),                _0_I_PI,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::acosh(Complex::new(1_f64, 0_f64)),                 _0_I_2_PI,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::acosh(Complex::new(1.07810228857284_f64, 0_f64)),  _FRAC_PI_8_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(1.14023832107643_f64, 0_f64)),  _FRAC_PI_6_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(1.32460908925201_f64, 0_f64)),  _FRAC_PI_4_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(1.60028685770239_f64, 0_f64)),  _FRAC_PI_3_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(2.50917847865806_f64, 0_f64)),  _FRAC_PI_2_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acosh(Complex::new(11.5919532755215_f64, 0_f64)),  _PI_I_0,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::acosh(Complex::new(267.746761483748_f64, 0_f64)),  _2_PI_I_0,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_acosh_special_values() {
    assert_eq!(
        Complex::acosh(Complex::new(0_f64, 0_f64)),
        Complex::new(0_f64, f64::consts::FRAC_PI_2)
    );

    assert_eq!(
        Complex::acosh(Complex::new(0_f64, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, f64::consts::FRAC_PI_2)
    );
    assert_eq!(
        Complex::acosh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, f64::consts::FRAC_PI_2)
    );
    assert_eq!(
        Complex::acosh(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, f64::consts::FRAC_PI_2)
    );

    let z_nan0 = Complex::acosh(Complex::new(0_f64, <f64>::NAN));
    assert!(z_nan0.real().is_nan());
    assert!(z_nan0.imaginary().is_nan());

    let z_nan1 = Complex::acosh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan1.real().is_nan());
    assert!(z_nan1.imaginary().is_nan());

    let z_nan2 = Complex::acosh(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    assert_eq!(
        Complex::acosh(Complex::new(<f64>::NEG_INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(<f64>::INFINITY, f64::consts::PI)
    );
    assert_eq!(
        Complex::acosh(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(<f64>::INFINITY, 0_f64)
    );
    assert_eq!(
        Complex::acosh(Complex::new(<f64>::NEG_INFINITY, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, 3_f64 * f64::consts::FRAC_PI_4)
    );

    let z_nan3 = Complex::acosh(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan3.real().is_infinite());
    assert!(z_nan3.imaginary().is_nan());

    let z_nan4 = Complex::acosh(Complex::new(<f64>::NEG_INFINITY, <f64>::NAN));
    assert!(z_nan4.real().is_infinite());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::acosh(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::acosh(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_nan());

    let z_nan7 = Complex::acosh(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan8 = Complex::acosh(Complex::new(<f64>::NAN, <f64>::INFINITY));
    assert!(z_nan8.real().is_infinite());
    assert!(z_nan8.imaginary().is_nan());

    let z_nan9 = Complex::acosh(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan9.real().is_nan());
    assert!(z_nan9.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_sinh() {
    assert_relative_eq!(Complex::sinh(_0_I_0),    _0_I_0,                                      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_1_I_0),    Complex::new(1.17520119364380_f64, 0_f64),   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_1),    Complex::new(0_f64, 0.841470984807897_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_NEG1_I_0), Complex::new(-1.17520119364380_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_NEG1), Complex::new(0_f64, -0.841470984807897_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::sinh(_0_I_FRAC_PI_8), Complex::new(0_f64, 0.382683432365090_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_FRAC_PI_6), Complex::new(0_f64, 0.500000000000000_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_FRAC_PI_4), Complex::new(0_f64, 0.707106781186548_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_FRAC_PI_3), Complex::new(0_f64, 0.866025403784439_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_FRAC_PI_2), Complex::new(0_f64, 1_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_PI),        Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_0_I_2_PI),      Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::sinh(_FRAC_PI_8_I_0), Complex::new(0.402870381917066_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_FRAC_PI_6_I_0), Complex::new(0.547853473888040_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_FRAC_PI_4_I_0), Complex::new(0.868670961486010_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_FRAC_PI_3_I_0), Complex::new(1.24936705052398_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_FRAC_PI_2_I_0), Complex::new(2.30129890230729_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_PI_I_0),        Complex::new(11.5487393572577_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sinh(_2_PI_I_0),      Complex::new(267.744894041017_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_sinh_special_values() {
    assert_eq!(Complex::sinh(Complex::new(0_f64, 0_f64)), Complex::new(0_f64, 0_f64));

    let z_nan0 = Complex::sinh(Complex::new(0_f64, <f64>::INFINITY));
    assert_eq!(z_nan0.real(), 0_f64);
    assert!(z_nan0.imaginary().is_nan());

    let z_nan1 = Complex::sinh(Complex::new(0_f64, <f64>::NAN));
    assert_eq!(z_nan1.real(), 0_f64);
    assert!(z_nan1.imaginary().is_nan());

    let z_nan2 = Complex::sinh(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::sinh(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    assert_eq!(
        Complex::sinh(Complex::new(<f64>::INFINITY, 0_f64)),
        Complex::new(<f64>::INFINITY, 0_f64)
    );

    assert_eq!(
        Complex::sinh(Complex::new(<f64>::INFINITY, 0_f64)),
        Complex::new(<f64>::INFINITY, 0_f64)
    );
    assert_eq!(
        Complex::sinh(Complex::new(<f64>::INFINITY, -<f64>::MIN_POSITIVE)),
        Complex::new(<f64>::INFINITY, -<f64>::INFINITY)
    );
    assert_eq!(
        Complex::sinh(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(<f64>::INFINITY, <f64>::INFINITY)
    );

    let z_nan4 = Complex::sinh(Complex::new(<f64>::INFINITY, <f64>::INFINITY));
    assert!(z_nan4.real().is_infinite());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::sinh(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan5.real().is_infinite());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::sinh(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan6.real().is_nan());
    assert_eq!(z_nan6.imaginary(), 0_f64);

    let z_nan7 = Complex::sinh(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan8 = Complex::sinh(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan8.real().is_nan());
    assert!(z_nan8.imaginary().is_nan());

    let z_nan9 = Complex::sinh(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan9.real().is_nan());
    assert!(z_nan9.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_asinh() {
    assert_relative_eq!(Complex::asinh(_0_I_0),    _0_I_0,                                      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(1.17520119364380_f64, 0_f64)),   _1_I_0,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 0.841470984807897_f64)),  _0_I_1,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(-1.17520119364380_f64, 0_f64)),  _NEG1_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0_f64, -0.841470984807897_f64)), _0_I_NEG1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 0.382683432365090_f64)), _0_I_FRAC_PI_8, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 0.500000000000000_f64)), _0_I_FRAC_PI_6, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 0.707106781186548_f64)), _0_I_FRAC_PI_4, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 0.866025403784439_f64)), _0_I_FRAC_PI_3, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 1_f64)),                 _0_I_FRAC_PI_2, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 0_f64)),                 _0_I_PI, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::asinh(Complex::new(0_f64, 0_f64)),                 _0_I_2_PI, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::asinh(Complex::new(0.402870381917066_f64, 0_f64)), _FRAC_PI_8_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0.547853473888040_f64, 0_f64)), _FRAC_PI_6_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(0.868670961486010_f64, 0_f64)), _FRAC_PI_4_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(1.24936705052398_f64, 0_f64)),  _FRAC_PI_3_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(2.30129890230729_f64, 0_f64)),  _FRAC_PI_2_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(11.5487393572577_f64, 0_f64)),  _PI_I_0,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asinh(Complex::new(267.744894041017_f64, 0_f64)),  _2_PI_I_0,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_asinh_special_values() {
    assert_eq!(Complex::asinh(Complex::new(0_f64, 0_f64)), Complex::new(0_f64, 0_f64));

    assert_eq!(
        Complex::asinh(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, f64::consts::FRAC_PI_2)
    );

    let z_nan0 = Complex::asinh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan0.real().is_nan());
    assert!(z_nan0.imaginary().is_nan());

    assert_eq!(
        Complex::asinh(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(<f64>::INFINITY, 0_f64)
    );

    assert_eq!(
        Complex::asinh(Complex::new(<f64>::INFINITY, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, f64::consts::FRAC_PI_4)
    );

    let z_nan1 = Complex::asinh(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan1.real().is_infinite());
    assert!(z_nan1.imaginary().is_nan());

    let z_nan2 = Complex::asinh(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan2.real().is_nan());
    assert_eq!(z_nan2.imaginary(), 0_f64);

    let z_nan3 = Complex::asinh(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    let z_nan4 = Complex::asinh(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::asinh(Complex::new(<f64>::NAN, <f64>::INFINITY));
    assert!(z_nan5.real().is_infinite());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::asinh(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_tanh() {
    assert_relative_eq!(Complex::tanh(_0_I_0),    _0_I_0,                                      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_1_I_0),    Complex::new(0.761594155955765_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_0_I_1),    Complex::new(0_f64, 1.55740772465490_f64),   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_NEG1_I_0), Complex::new(-0.761594155955765_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_0_I_NEG1), Complex::new(0_f64, -1.55740772465490_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::tanh(_0_I_FRAC_PI_8), Complex::new(0_f64, 0.414213562373095_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_0_I_FRAC_PI_6), Complex::new(0_f64, 0.577350269189626_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_0_I_FRAC_PI_4), Complex::new(0_f64, 1_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_0_I_FRAC_PI_3), Complex::new(0_f64, 1.73205080756888_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::tanh(_0_I_FRAC_PI_2), Complex::new(0_64, <f64>::INFINITY),        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_0_I_PI),        Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_0_I_2_PI),      Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::tanh(_FRAC_PI_8_I_0), Complex::new(0.373684747901215_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_FRAC_PI_6_I_0), Complex::new(0.480472778156452_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_FRAC_PI_4_I_0), Complex::new(0.655794202632672_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_FRAC_PI_3_I_0), Complex::new(0.780714435359268_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_FRAC_PI_2_I_0), Complex::new(0.917152335667274_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_PI_I_0),        Complex::new(0.996272076220750_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tanh(_2_PI_I_0),      Complex::new(0.999993025339611_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_tanh_imaginary_pi_over_two_periodic() {
    for k in 0..100 {
        let z = Complex::new(0_f64, f64::consts::FRAC_PI_2 + (k as f64) * f64::consts::PI);
        let result = z.tanh();

        assert!(result.is_nan());
    }

    for k in 0..100 {
        let z = Complex::new(0_f64, f64::consts::FRAC_PI_2 - (k as f64) * f64::consts::PI);
        let result = z.tanh();

        assert!(result.is_nan());
    }
}

#[test]
fn test_complex_tanh_special_values() {
    assert_eq!(Complex::tanh(_0_I_0), _0_I_0);
    assert_eq!(Complex::tanh(Complex::new(<f64>::INFINITY, -<f64>::MIN_POSITIVE)), _1_I_0);
    assert_eq!(Complex::tanh(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)), _1_I_0);
    assert_eq!(
        Complex::tanh(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(1_f64, 0_f64)
    );
    assert_eq!(Complex::tanh(Complex::new(<f64>::INFINITY, 0_f64)), Complex::new(1_f64, 0_f64));
    assert_eq!(Complex::tanh(Complex::new(<f64>::INFINITY, <f64>::INFINITY)), _1_I_0);
    assert_eq!(Complex::tanh(Complex::new(<f64>::INFINITY, <f64>::NAN)), Complex::new(1_f64, 0_f64));

    let z_nan0 = Complex::tanh(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan0.real().is_nan());
    assert_eq!(z_nan0.imaginary(), 0_f64);

    let z_nan1 = Complex::tanh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::INFINITY));
    assert!(z_nan1.real().is_nan());
    assert!(z_nan1.imaginary().is_nan());

    let z_nan2 = Complex::tanh(Complex::new(0_f64, <f64>::INFINITY));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::tanh(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    let z_nan4 = Complex::tanh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::tanh(Complex::new(0_f64, <f64>::NAN));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::tanh(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_nan());

    let z_nan7 = Complex::tanh(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan8 = Complex::tanh(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan8.real().is_nan());
    assert!(z_nan8.imaginary().is_nan());

    let z_nan9 = Complex::tanh(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan9.real().is_nan());
    assert!(z_nan9.imaginary().is_nan());

    let z_nan10 = Complex::tanh(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan10.real().is_nan());
    assert!(z_nan10.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_atanh() {
    assert_relative_eq!(Complex::atanh(_0_I_0),    _0_I_0,                                      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(_1_I_0),    Complex::new(<f64>::INFINITY, 0_f64),        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(_0_I_1),    Complex::new(0_f64, 0.785398163397448_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(_NEG1_I_0), Complex::new(<f64>::NEG_INFINITY, 0_f64),    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(_0_I_NEG1), Complex::new(0_f64, -0.785398163397448_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::atanh(Complex::new(0_f64, 0.414213562373095_f64)), _0_I_FRAC_PI_8, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0_f64, 0.577350269189626_f64)), _0_I_FRAC_PI_6, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0_f64, 1_f64)),                 _0_I_FRAC_PI_4, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0_f64, 1.73205080756888_f64)),  _0_I_FRAC_PI_3, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(<f64>::INFINITY, 0_f64)),       _0_I_FRAC_PI_2, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::atanh(Complex::new(0_f64, 0_f64)),                 _0_I_PI,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::atanh(Complex::new(0_f64, 0_f64)),                 _0_I_2_PI,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::atanh(Complex::new(0.373684747901215_f64, 0_f64)), _FRAC_PI_8_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0.480472778156452_f64, 0_f64)), _FRAC_PI_6_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0.655794202632672_f64, 0_f64)), _FRAC_PI_4_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0.780714435359268_f64, 0_f64)), _FRAC_PI_3_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0.917152335667274_f64, 0_f64)), _FRAC_PI_2_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0.996272076220750_f64, 0_f64)), _PI_I_0,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atanh(Complex::new(0.999993025339611_f64, 0_f64)), _2_PI_I_0,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_atanh_special_values() {
    assert_eq!(Complex::atanh(_0_I_0), _0_I_0);

    let z_nan0 = Complex::atanh(Complex::new(0_f64, <f64>::NAN));
    assert_eq!(z_nan0.real(), 0_f64);
    assert!(z_nan0.imaginary().is_nan());

    assert_eq!(Complex::atanh(Complex::new(1_f64, 0_f64)), Complex::new(<f64>::INFINITY, 0_f64));
    assert_eq!(
        Complex::atanh(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(0_f64, f64::consts::FRAC_PI_2)
    );

    let z_nan1 = Complex::atanh(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan1.real().is_nan());
    assert!(z_nan1.imaginary().is_nan());

    assert_eq!(
        Complex::atanh(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(0_f64, f64::consts::FRAC_PI_2)
    );
    assert_eq!(
        Complex::atanh(Complex::new(<f64>::INFINITY, <f64>::INFINITY)),
        Complex::new(0_f64, f64::consts::FRAC_PI_2)
    );

    let z_nan2 = Complex::atanh(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert_eq!(z_nan2.real(), 0_f64);
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::atanh(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    let z_nan4 = Complex::atanh(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::atanh(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    assert_eq!(
        Complex::atanh(Complex::new(<f64>::NAN, <f64>::INFINITY)),
        Complex::new(0_f64, f64::consts::FRAC_PI_2)
    );

    let z_nan6 = Complex::atanh(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_nan());
}
