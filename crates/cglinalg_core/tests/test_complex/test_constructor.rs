use approx_cmp::assert_relative_eq;
use cglinalg_core::Complex;
use cglinalg_trigonometry::Radians;

#[test]
fn test_from_angle1() {
    let angle = Radians(0_f64);
    let expected = Complex::new(1_f64, 0_f64);
    let result = Complex::from_angle(angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle2() {
    let angle = Radians(core::f64::consts::FRAC_PI_2);
    let expected = Complex::new(0_f64, 1_f64);
    let result = Complex::from_angle(angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle3() {
    let angle = Radians(core::f64::consts::PI);
    let expected = Complex::new(-1_f64, 0_f64);
    let result = Complex::from_angle(angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle4() {
    let angle = Radians(3_f64 * core::f64::consts::FRAC_PI_2);
    let expected = Complex::new(0_f64, -1_f64);
    let result = Complex::from_angle(angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle5() {
    let angle = Radians(2_f64 * core::f64::consts::PI);
    let expected = Complex::new(1_f64, 0_f64);
    let result = Complex::from_angle(angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle_norm() {
    let angle = Radians(493_f64);
    let z = Complex::from_angle(angle);

    assert_relative_eq!(z.norm(), 1_f64, abs_diff_all <= <f64>::EPSILON, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_polar_decomposition_norm() {
    let angle = Radians(493_f64);
    let radius = 5_f64;
    let z = Complex::from_polar_decomposition(radius, angle);

    assert_eq!(z.norm(), radius);
}

#[test]
fn test_from_polar_decomposition1() {
    let angle = Radians(0_f64);
    let radius = 5_f64;
    let expected = Complex::new(5_f64, 0_f64);
    let result = Complex::from_polar_decomposition(radius, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_polar_decomposition2() {
    let angle = Radians(core::f64::consts::FRAC_PI_2);
    let radius = 5_f64;
    let expected = Complex::new(0_f64, 5_f64);
    let result = Complex::from_polar_decomposition(radius, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_polar_decomposition3() {
    let angle = Radians(core::f64::consts::PI);
    let radius = 5_f64;
    let expected = Complex::new(-5_f64, 0_f64);
    let result = Complex::from_polar_decomposition(radius, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_polar_decomposition4() {
    let angle = Radians(3_f64 * core::f64::consts::FRAC_PI_2);
    let radius = 5_f64;
    let expected = Complex::new(0_f64, -5_f64);
    let result = Complex::from_polar_decomposition(radius, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_polar_decomposition5() {
    let angle = Radians(2_f64 * core::f64::consts::PI);
    let radius = 5_f64;
    let expected = Complex::new(5_f64, 0_f64);
    let result = Complex::from_polar_decomposition(radius, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
