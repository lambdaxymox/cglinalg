use cglinalg_core::Complex;

#[test]
fn test_inverse_zero() {
    let zero: Complex<f64> = Complex::zero();

    assert!(zero.try_inverse().is_none());
}

#[test]
fn test_inverse_unit_re() {
    let one: Complex<f64> = Complex::unit_re();

    assert_eq!(one.try_inverse(), Some(one));
}

#[test]
fn test_inverse_unit_im() {
    let i: Complex<f64> = Complex::unit_im();

    assert_eq!(i.try_inverse(), Some(-i));
}

#[test]
fn test_inverse_real() {
    let z = Complex::from_real(2_f64);
    let expected = Some(Complex::from_real(1_f64 / 2_f64));
    let result = z.try_inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_inverse_imaginary() {
    let z = Complex::from_imaginary(4_f64);
    let expected = Some(Complex::from_imaginary(-1_f64 / 4_f64));
    let result = z.try_inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_inverse_complex() {
    let z = Complex::new(1_f64, 2_f64);
    let expected = Some(Complex::new(1_f64 / 5_f64, -2_f64 / 5_f64));
    let result = z.try_inverse();

    assert_eq!(result, expected);
}
