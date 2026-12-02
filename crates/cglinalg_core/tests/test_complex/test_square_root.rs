use approx_cmp::assert_relative_eq;
use cglinalg_core::Complex;
use cglinalg_trigonometry::Radians;

use core::f64;

#[test]
fn test_square_root_zero() {
    let zero: Complex<f64> = Complex::zero();

    assert_eq!(zero.sqrt(), zero);
}

#[test]
fn test_square_root_one() {
    let one: Complex<f64> = Complex::one();

    assert_eq!(one.sqrt(), one);
}

#[test]
fn test_square_root_real() {
    let z = Complex::from_real(2_f64);
    let expected = Complex::from_real(f64::sqrt(2_f64));
    let result = z.sqrt();

    assert_eq!(result, expected);
    assert_relative_eq!(result * result, z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_i() {
    let i: Complex<f64> = Complex::unit_im();
    let expected = (1_f64 / f64::sqrt(2_f64)) * Complex::new(1_f64, 1_f64);
    let result = i.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * result, i, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_minus_i() {
    let i: Complex<f64> = Complex::unit_im();
    let expected = (1_f64 / f64::sqrt(2_f64)) * Complex::new(1_f64, -1_f64);
    let result = (-i).sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * result, -i, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_complex() {
    let z = Complex::new(2_f64, 5_f64);
    let expected = Complex::new(1.9216093264675973_f64, 1.3009928530039094_f64);
    let result = z.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * result, z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_square_root_large_input1() {
    // value = 9.480751908109174e153_f64
    let value = f64::sqrt(<f64>::MAX) / f64::sqrt(2_f64);
    let z = Complex::new(value, value);
    let expected = Complex::new(1.06977941273076882e77, 4.43117141500609302e76);
    let sqrt_z = z.sqrt();
    let result = sqrt_z;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-16, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(sqrt_z * sqrt_z, z, abs_diff_all <= 1e-16, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_square_root_large_input2() {
    // value = 9.480751908109174e153_f64
    let value = f64::sqrt(<f64>::MAX) / f64::sqrt(2_f64);
    let z = Complex::new(-value, -value);
    let expected = Complex::new(4.43117141500609302e76, -1.06977941273076882e77);
    let sqrt_z = z.sqrt();
    let result = sqrt_z;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-16, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(sqrt_z * sqrt_z, z, abs_diff_all <= 1e-16, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_square_root_large_input3() {
    let z = Complex::new(7.059507001456394e153, 1.1468385853229968e151);
    let expected = Complex::new(8.40209001328809051e76, 6.82472208408411659e73);
    let sqrt_z = z.sqrt();
    let result = sqrt_z;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-16, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(
        (sqrt_z * sqrt_z).imaginary(),
        z.imaginary(),
        abs_diff_all <= 1e-10,
        relative_all <= 1e-15
    );
}

#[test]
fn test_complex_square_root_negative_value_squared1() {
    let scale = 100_f64;
    let angle = Radians(-f64::consts::FRAC_PI_3);
    let z = Complex::from_polar_decomposition(scale, angle);
    let expected = -z;
    let result = (-z).sqrt() * (-z).sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_square_root_negative_value_squared2() {
    let scale = 100_f64;
    let angle = Radians(-f64::consts::FRAC_PI_3 + 2_f64 * f64::consts::PI * 30_f64);
    let z = Complex::from_polar_decomposition(scale, angle);
    let expected = -z;
    let result = (-z).sqrt() * (-z).sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_complex_square_root_negative_value_squared_many1() {
    let scale = 100_f64;
    let base_angle = Radians(0_f64);
    for i in 0..400 {
        let angle = base_angle + Radians(f64::consts::FRAC_PI_8 * (i as f64));
        let z = Complex::from_polar_decomposition(scale, angle);
        let expected = -z;
        let result = (-z).sqrt() * (-z).sqrt();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_complex_square_root_negative_value_squared_many2() {
    let scale = 100_f64;
    let base_angle = Radians(0_f64);
    for i in 0..400 {
        let angle = base_angle - Radians(f64::consts::FRAC_PI_8 * (i as f64));
        let z = Complex::from_polar_decomposition(scale, angle);
        let expected = -z;
        let result = (-z).sqrt() * (-z).sqrt();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}
