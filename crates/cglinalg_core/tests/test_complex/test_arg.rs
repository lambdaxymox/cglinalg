use cglinalg_core::Complex;

use core::f64;

#[test]
fn test_arg_unit_im() {
    let i: Complex<f64> = Complex::unit_im();
    let expected = f64::consts::FRAC_PI_2;
    let result = i.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_arg_unit_re() {
    let one: Complex<f64> = Complex::unit_re();
    let expected = 0_f64;
    let result = one.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_arg_minus_unit_im() {
    let minus_i: Complex<f64> = -Complex::unit_im();
    let expected = -f64::consts::FRAC_PI_2;
    let result = minus_i.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_arg_minus_unit_re() {
    let minus_one: Complex<f64> = -Complex::unit_re();
    let expected = -f64::consts::PI;
    let result = minus_one.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_arg_complex1() {
    let z = Complex::new(1_f64, 1_f64);
    let expected = f64::consts::FRAC_PI_4;
    let result = z.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_arg_complex2() {
    let z = Complex::new(1_f64, -1_f64);
    let expected = -f64::consts::FRAC_PI_4;
    let result = z.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_arg_complex3() {
    let z = Complex::new(-1_f64, 1_f64);
    let expected = 3_f64 * f64::consts::FRAC_PI_4;
    let result = z.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_arg_complex4() {
    let z = Complex::new(-1_f64, -1_f64);
    let expected = -3_f64 * f64::consts::FRAC_PI_4;
    let result = z.arg();

    assert_eq!(result, expected);
}
