use approx_cmp::assert_relative_eq;
use cglinalg_core::Complex;

use core::f64;

const _0_I_0: Complex<f64> = Complex::new(0_f64, 0_f64);
const _1_I_0: Complex<f64> = Complex::new(1_f64, 0_f64);
const _0_I_1: Complex<f64> = Complex::new(0_f64, 1_f64);
const _NEG1_I_0: Complex<f64> = Complex::new(-1_f64, 0_f64);
const _0_I_NEG1: Complex<f64> = Complex::new(0_f64, -1_f64);
const _0_I_INF: Complex<f64> = Complex::new(0_f64, <f64>::INFINITY);
const _0_I_NEGINF: Complex<f64> = Complex::new(0_f64, <f64>::NEG_INFINITY);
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

#[rustfmt::skip]
#[test]
fn test_complex_cos() {
    assert_relative_eq!(Complex::cos(_0_I_0),         Complex::new(1_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_1_I_0),         Complex::new(0.540302305868140_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_NEG1_I_0),      Complex::new(0.540302305868140_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_1),         Complex::new(1.54308063481524_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_NEG1),      Complex::new(1.54308063481524_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::cos(_0_I_FRAC_PI_8), Complex::new(1.07810228857284_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_FRAC_PI_6), Complex::new(1.14023832107643_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_FRAC_PI_4), Complex::new(1.32460908925201_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_FRAC_PI_3), Complex::new(1.60028685770239_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_FRAC_PI_2), Complex::new(2.50917847865806_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_PI),        Complex::new(11.5919532755215_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_0_I_2_PI),      Complex::new(267.746761483748_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::cos(_FRAC_PI_8_I_0), Complex::new(0.923879532511287_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_FRAC_PI_6_I_0), Complex::new(0.866025403784439_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_FRAC_PI_4_I_0), Complex::new(0.707106781186548_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_FRAC_PI_3_I_0), Complex::new(0.500000000000000_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_FRAC_PI_2_I_0), Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_PI_I_0),        Complex::new(-1_f64, 0_f64),                abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::cos(_2_PI_I_0),      Complex::new(1_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_cos_special_values() {
    assert_eq!(Complex::cos(Complex::new(0_f64, 0_f64)), Complex::new(1_f64, 0_f64));
    assert_eq!(
        Complex::cos(Complex::new(0_f64, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, 0_f64)
    );
    assert_eq!(
        Complex::cos(Complex::new(0_f64, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, 0_f64)
    );

    let z_nan0 = Complex::cos(Complex::new(0_f64, <f64>::NAN));
    assert!(z_nan0.real().is_nan());
    assert_eq!(z_nan0.imaginary(), 0_f64);

    assert_eq!(
        Complex::cos(Complex::new(-<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, <f64>::INFINITY)
    );
    assert_eq!(
        Complex::cos(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, <f64>::NEG_INFINITY)
    );

    let z_nan1 = Complex::cos(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan1.real().is_nan());
    assert!(z_nan1.imaginary().is_nan());

    let z_nan2 = Complex::cos(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::cos(Complex::new(<f64>::INFINITY, 0_f64));
    assert!(z_nan3.real().is_nan());
    assert_eq!(z_nan3.imaginary(), 0_f64);

    let z_nan4 = Complex::cos(Complex::new(<f64>::INFINITY, -<f64>::MIN_POSITIVE));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::cos(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::cos(Complex::new(<f64>::INFINITY, <f64>::INFINITY));
    assert_eq!(z_nan6.real(), <f64>::INFINITY);
    assert!(z_nan6.imaginary().is_nan());

    let z_nan7 = Complex::cos(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan8 = Complex::cos(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan8.real().is_nan());
    assert_eq!(z_nan8.imaginary(), 0_f64);

    let z_nan9 = Complex::cos(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan9.real().is_nan());
    assert!(z_nan9.imaginary().is_nan());

    let z_nan10 = Complex::cos(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan10.real().is_nan());
    assert!(z_nan10.imaginary().is_nan());

    let z_nan11 = Complex::cos(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan11.real().is_nan());
    assert!(z_nan11.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_acos() {
    assert_relative_eq!(Complex::acos(_1_I_0),    Complex::new(0_f64, 0_f64),                                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(_NEG1_I_0), _PI_I_0,                                                    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(_0_I_1),    Complex::new(1.57079632679490_f64, -0.881373587019543_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(_0_I_NEG1), Complex::new(1.57079632679490_f64, 0.881373587019543_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::acos(Complex::new(1.07810228857284_f64, 0_f64)), _0_I_FRAC_PI_8, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(1.14023832107643_f64, 0_f64)), _0_I_FRAC_PI_6, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(1.32460908925201_f64, 0_f64)), _0_I_FRAC_PI_4, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(1.60028685770239_f64, 0_f64)), _0_I_FRAC_PI_3, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(2.50917847865806_f64, 0_f64)), _0_I_FRAC_PI_2, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(11.5919532755215_f64, 0_f64)), _0_I_PI,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(267.746761483748_f64, 0_f64)), _0_I_2_PI,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::acos(Complex::new(0.923879532511287_f64, 0_f64)), _FRAC_PI_8_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(0.866025403784439_f64, 0_f64)), _FRAC_PI_6_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(0.707106781186548_f64, 0_f64)), _FRAC_PI_4_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(0.500000000000000_f64, 0_f64)), _FRAC_PI_3_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(0_f64, 0_f64)),                 _FRAC_PI_2_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::acos(Complex::new(-1_f64, 0_f64)),                _PI_I_0,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::acos(Complex::new(1_f64, 0_f64)),              _2_PI_I_0,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_acos_special_values() {
    assert_eq!(
        Complex::acos(Complex::new(0_f64, 0_f64)),
        Complex::new(f64::consts::FRAC_PI_2, -0_f64)
    );
    assert_eq!(
        Complex::acos(Complex::new(-0_f64, 0_f64)),
        Complex::new(f64::consts::FRAC_PI_2, -0_f64)
    );

    let z_nan0 = Complex::acos(Complex::new(0_f64, <f64>::NAN));
    assert_eq!(z_nan0.real(), f64::consts::FRAC_PI_2);
    assert!(z_nan0.imaginary().is_nan());

    let z_nan1 = Complex::acos(Complex::new(-0_f64, <f64>::NAN));
    assert_eq!(z_nan1.real(), f64::consts::FRAC_PI_2);
    assert!(z_nan1.imaginary().is_nan());

    assert_eq!(
        Complex::acos(Complex::new(-<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(f64::consts::FRAC_PI_2, -<f64>::INFINITY)
    );
    assert_eq!(
        Complex::acos(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(f64::consts::FRAC_PI_2, -<f64>::INFINITY)
    );

    let z_nan2 = Complex::acos(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::acos(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    assert_eq!(
        Complex::acos(Complex::new(-<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(f64::consts::PI, -<f64>::INFINITY)
    );
    assert_eq!(
        Complex::acos(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(0_f64, -<f64>::INFINITY)
    );
    assert_eq!(
        Complex::acos(Complex::new(-<f64>::INFINITY, <f64>::INFINITY)),
        Complex::new(3_f64 * f64::consts::FRAC_PI_4, -<f64>::INFINITY)
    );
    assert_eq!(
        Complex::acos(Complex::new(<f64>::INFINITY, <f64>::INFINITY)),
        Complex::new(f64::consts::FRAC_PI_4, -<f64>::INFINITY)
    );

    let z_nan4 = Complex::acos(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan4.real().is_nan());
    assert_eq!(z_nan4.imaginary(), <f64>::INFINITY);

    let z_nan5 = Complex::acos(Complex::new(-<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan5.real().is_nan());
    assert_eq!(z_nan5.imaginary(), -<f64>::INFINITY);

    let z_nan6 = Complex::acos(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_nan());

    let z_nan7 = Complex::acos(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan8 = Complex::acos(Complex::new(<f64>::NAN, <f64>::INFINITY));
    assert!(z_nan8.real().is_nan());
    assert_eq!(z_nan8.imaginary(), -<f64>::INFINITY);

    let z_nan9 = Complex::acos(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan9.real().is_nan());
    assert!(z_nan9.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_sin() {
    assert_relative_eq!(Complex::sin(_0_I_0),    Complex::new(0_f64, 0_f64),                  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_1_I_0),    Complex::new(0.841470984807897_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_NEG1_I_0), Complex::new(-0.841470984807897_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_1),    Complex::new(0_f64, 1.17520119364380_f64),   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_NEG1), Complex::new(0_f64, -1.17520119364380_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::sin(_0_I_FRAC_PI_8), Complex::new(0_f64, 0.402870381917066_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_FRAC_PI_6), Complex::new(0_f64, 0.547853473888040_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_FRAC_PI_4), Complex::new(0_f64, 0.868670961486010_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_FRAC_PI_3), Complex::new(0_f64, 1.24936705052398_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_FRAC_PI_2), Complex::new(0_f64, 2.30129890230729_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_PI),        Complex::new(0_f64, 11.5487393572577_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_0_I_2_PI),      Complex::new(0_f64, 267.744894041017_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::sin(_FRAC_PI_8_I_0), Complex::new(0.382683432365090_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_FRAC_PI_6_I_0), Complex::new(0.500000000000000_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_FRAC_PI_4_I_0), Complex::new(0.707106781186548_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_FRAC_PI_3_I_0), Complex::new(0.866025403784439_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_FRAC_PI_2_I_0), Complex::new(1_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_PI_I_0),        Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::sin(_2_PI_I_0),      Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_sin_special_values() {
    assert_eq!(Complex::sin(Complex::new(0_f64, 0_f64)), Complex::new(0_f64, 0_f64));
    assert_eq!(
        Complex::sin(Complex::new(0_f64, <f64>::INFINITY)),
        Complex::new(0_f64, <f64>::INFINITY)
    );

    let z_nan1 = Complex::sin(Complex::new(0_f64, <f64>::NAN));
    assert_eq!(z_nan1.real(), 0_f64);
    assert!(z_nan1.imaginary().is_nan());

    assert_eq!(
        Complex::sin(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(<f64>::INFINITY, <f64>::INFINITY)
    );

    let z_nan2 = Complex::sin(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::sin(Complex::new(<f64>::INFINITY, 0_f64));
    assert!(z_nan3.real().is_nan());
    assert_eq!(z_nan3.imaginary(), 0_f64);

    let z_nan4 = Complex::sin(Complex::new(<f64>::INFINITY, 0_f64));
    assert!(z_nan4.real().is_nan());
    assert_eq!(z_nan4.imaginary(), 0_f64);

    let z_nan5 = Complex::sin(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::sin(Complex::new(<f64>::INFINITY, <f64>::INFINITY));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_infinite());

    let z_nan7 = Complex::sin(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan8 = Complex::sin(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan8.real().is_nan());
    assert_eq!(z_nan8.imaginary(), 0_f64);

    let z_nan9 = Complex::sin(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan9.real().is_nan());
    assert!(z_nan9.imaginary().is_nan());

    let z_nan10 = Complex::sin(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan10.real().is_nan());
    assert!(z_nan10.imaginary().is_nan());

    let z_nan11 = Complex::sin(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan11.real().is_nan());
    assert!(z_nan11.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_asin() {
    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 0_f64)), _0_I_0,                                       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(_1_I_0),                     Complex::new(f64::consts::FRAC_PI_2, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(_NEG1_I_0),                  Complex::new(-f64::consts::FRAC_PI_2, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(_0_I_1),                     Complex::new(0_f64, 0.881373587019543_f64),   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(_0_I_NEG1),                  Complex::new(0_f64, -0.881373587019543_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 0.402870381917066_f64)), _0_I_FRAC_PI_8, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 0.547853473888040_f64)), _0_I_FRAC_PI_6, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 0.868670961486010_f64)), _0_I_FRAC_PI_4, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 1.24936705052398_f64)),  _0_I_FRAC_PI_3, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 2.30129890230729_f64)),  _0_I_FRAC_PI_2, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 11.5487393572577_f64)),  _0_I_PI,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0_f64, 267.744894041017_f64)),  _0_I_2_PI,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::asin(Complex::new(0.382683432365090_f64, 0_f64)), _FRAC_PI_8_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0.500000000000000_f64, 0_f64)), _FRAC_PI_6_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0.707106781186548_f64, 0_f64)), _FRAC_PI_4_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(0.866025403784439_f64, 0_f64)), _FRAC_PI_3_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::asin(Complex::new(1_f64, 0_f64)),                 _FRAC_PI_2_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::asin(Complex::new(0_f64, 0_f64)),                 _PI_I_0,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::asin(Complex::new(0_f64, 0_f64)),                 _2_PI_I_0,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_asin_special_values() {
    assert_eq!(Complex::asin(Complex::new(0_f64, 0_f64)), Complex::new(0_f64, 0_f64));
    assert_eq!(
        Complex::asin(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(0_f64, <f64>::INFINITY)
    );

    let z_nan0 = Complex::asin(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan0.real().is_nan());
    assert!(z_nan0.imaginary().is_nan());

    assert_eq!(
        Complex::asin(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(f64::consts::FRAC_PI_2, <f64>::INFINITY)
    );
    assert_eq!(
        Complex::asin(Complex::new(<f64>::INFINITY, <f64>::INFINITY)),
        Complex::new(f64::consts::FRAC_PI_4, <f64>::INFINITY)
    );

    let z_nan1 = Complex::asin(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan1.real().is_nan());
    assert_eq!(z_nan1.imaginary(), <f64>::NEG_INFINITY);

    let z_nan2 = Complex::asin(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::asin(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    let z_nan4 = Complex::asin(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::asin(Complex::new(<f64>::NAN, <f64>::INFINITY));
    assert!(z_nan5.real().is_nan());
    assert_eq!(z_nan5.imaginary(), <f64>::INFINITY);

    let z_nan6 = Complex::asin(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_tan() {
    assert_relative_eq!(Complex::tan(_0_I_0),    Complex::new(0_f64, 0_f64),                  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_1_I_0),    Complex::new(1.55740772465490_f64, 0_f64),   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_NEG1_I_0), Complex::new(-1.55740772465490_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_1),    Complex::new(0_f64, 0.761594155955765_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_NEG1), Complex::new(0_f64, -0.761594155955765_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::tan(_0_I_FRAC_PI_8), Complex::new(0_f64, 0.373684747901215_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_FRAC_PI_6), Complex::new(0_f64, 0.480472778156452_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_FRAC_PI_4), Complex::new(0_f64, 0.655794202632672_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_FRAC_PI_3), Complex::new(0_f64, 0.780714435359268_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_FRAC_PI_2), Complex::new(0_f64, 0.917152335667274_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_PI),        Complex::new(0_f64, 0.996272076220750_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_0_I_2_PI),      Complex::new(0_f64, 0.999993025339611_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::tan(_FRAC_PI_8_I_0), Complex::new(0.414213562373095_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_FRAC_PI_6_I_0), Complex::new(0.577350269189626_f64, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_FRAC_PI_4_I_0), Complex::new(1_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_FRAC_PI_3_I_0), Complex::new(1.73205080756888_f64, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::tan(_FRAC_PI_2_I_0), Complex::new(<f64>::INFINITY, 0_f64),      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_PI_I_0),        Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::tan(_2_PI_I_0),      Complex::new(0_f64, 0_f64),                 abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_tan_special_values() {
    assert_eq!(Complex::tan(Complex::new(0_f64, 0_f64)), Complex::new(0_f64, 0_f64));
    assert_eq!(
        Complex::tan(Complex::new(-<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(-0_f64, 1_f64)
    );
    assert_eq!(Complex::tan(Complex::new(0_f64, <f64>::INFINITY)), Complex::new(0_f64, 1_f64));
    assert_eq!(
        Complex::tan(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(0_f64, 1_f64)
    );

    let z_nan0 = Complex::tan(Complex::new(0_f64, <f64>::NAN));
    assert_eq!(z_nan0.real(), 0_f64);
    assert!(z_nan0.imaginary().is_nan());

    let z_nan1 = Complex::tan(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan1.real().is_nan());
    assert!(z_nan1.imaginary().is_nan());

    let z_nan2 = Complex::tan(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    let z_nan3 = Complex::tan(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE));
    assert!(z_nan3.real().is_nan());
    assert!(z_nan3.imaginary().is_nan());

    assert_eq!(
        Complex::tan(Complex::new(<f64>::INFINITY, <f64>::INFINITY)),
        Complex::new(0_f64, 1_f64)
    );

    let z_nan4 = Complex::tan(Complex::new(<f64>::INFINITY, <f64>::NAN));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::tan(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::tan(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan6.real().is_nan());
    assert!(z_nan6.imaginary().is_nan());

    let z_nan7 = Complex::tan(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());

    let z_nan8 = Complex::tan(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan8.real().is_nan());
    assert!(z_nan8.imaginary().is_nan());
}

#[rustfmt::skip]
#[test]
fn test_complex_atan() {
    assert_relative_eq!(Complex::atan(_0_I_0),    Complex::new(0_f64, 0_f64),                   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(_1_I_0),    Complex::new(f64::consts::FRAC_PI_4, 0_f64),  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(_NEG1_I_0), Complex::new(-f64::consts::FRAC_PI_4, 0_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(_0_I_1),    Complex::new(0_f64, <f64>::INFINITY),         abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(_0_I_NEG1), Complex::new(0_f64, <f64>::NEG_INFINITY),     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0.373684747901215_f64)), _0_I_FRAC_PI_8, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0.480472778156452_f64)), _0_I_FRAC_PI_6, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0.655794202632672_f64)), _0_I_FRAC_PI_4, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0.780714435359268_f64)), _0_I_FRAC_PI_3, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0.917152335667274_f64)), _0_I_FRAC_PI_2, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0.996272076220750_f64)), _0_I_PI,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0.999993025339611_f64)), _0_I_2_PI,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(Complex::atan(Complex::new(0.414213562373095_f64, 0_f64)), _FRAC_PI_8_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(0.577350269189626_f64, 0_f64)), _FRAC_PI_6_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(1_f64, 0_f64)),                 _FRAC_PI_4_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(Complex::atan(Complex::new(1.73205080756888_f64, 0_f64)),  _FRAC_PI_3_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::atan(Complex::new(<f64>::INFINITY, 0_f64)),         _FRAC_PI_2_I_0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0_f64)),                 _PI_I_0,        abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    // assert_relative_eq!(Complex::atan(Complex::new(0_f64, 0_f64)),                 _2_PI_I_0,      abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_atan_special_values() {
    assert_eq!(Complex::atan(Complex::new(0_f64, 0_f64)), Complex::new(0_f64, 0_f64));

    let z_nan0 = Complex::atan(Complex::new(0_f64, <f64>::NAN));
    assert!(z_nan0.real().is_nan());
    assert!(z_nan0.imaginary().is_nan());

    assert_eq!(
        Complex::atan(Complex::new(1_f64, 0_f64)),
        Complex::new(f64::consts::FRAC_PI_4, 0_f64)
    );
    assert_eq!(
        Complex::atan(Complex::new(<f64>::MIN_POSITIVE, <f64>::INFINITY)),
        Complex::new(f64::consts::FRAC_PI_2, 0_f64)
    );

    let z_nan1 = Complex::atan(Complex::new(-<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan1.real().is_nan());
    assert!(z_nan1.imaginary().is_nan());

    let z_nan2 = Complex::atan(Complex::new(<f64>::MIN_POSITIVE, <f64>::NAN));
    assert!(z_nan2.real().is_nan());
    assert!(z_nan2.imaginary().is_nan());

    assert_eq!(
        Complex::atan(Complex::new(<f64>::INFINITY, <f64>::MIN_POSITIVE)),
        Complex::new(f64::consts::FRAC_PI_2, 0_f64)
    );
    assert_eq!(
        Complex::atan(Complex::new(<f64>::INFINITY, <f64>::INFINITY)),
        Complex::new(f64::consts::FRAC_PI_2, 0_f64)
    );
    assert_eq!(
        Complex::atan(Complex::new(<f64>::INFINITY, <f64>::NAN)),
        Complex::new(f64::consts::FRAC_PI_2, 0_f64)
    );

    let z_nan3 = Complex::atan(Complex::new(<f64>::NAN, 0_f64));
    assert!(z_nan3.real().is_nan());
    assert_eq!(z_nan3.imaginary(), 0_f64);

    let z_nan4 = Complex::atan(Complex::new(<f64>::NAN, -<f64>::MIN_POSITIVE));
    assert!(z_nan4.real().is_nan());
    assert!(z_nan4.imaginary().is_nan());

    let z_nan5 = Complex::atan(Complex::new(<f64>::NAN, <f64>::MIN_POSITIVE));
    assert!(z_nan5.real().is_nan());
    assert!(z_nan5.imaginary().is_nan());

    let z_nan6 = Complex::atan(Complex::new(<f64>::NAN, <f64>::INFINITY));
    assert!(z_nan6.real().is_nan());
    assert_eq!(z_nan6.imaginary(), 0_f64);

    let z_nan7 = Complex::atan(Complex::new(<f64>::NAN, <f64>::NAN));
    assert!(z_nan7.real().is_nan());
    assert!(z_nan7.imaginary().is_nan());
}
