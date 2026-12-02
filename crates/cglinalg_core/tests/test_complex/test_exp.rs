use approx_cmp::assert_relative_eq;
use cglinalg_core::Complex;

#[test]
fn test_exp_zero() {
    let zero: Complex<f64> = Complex::zero();
    let expected: Complex<f64> = Complex::unit_re();
    let result = zero.exp();

    assert_eq!(result, expected);
}

#[test]
fn test_exp_one() {
    let one: Complex<f64> = Complex::unit_re();
    let expected: Complex<f64> = Complex::from_real(f64::exp(1_f64));
    let result = one.exp();

    assert_eq!(result, expected);
}

#[test]
fn test_exp_i_pi() {
    let i: Complex<f64> = Complex::unit_im();
    let expected: Complex<f64> = Complex::from_real(-1_f64);
    let result = (i * core::f64::consts::PI).exp();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
