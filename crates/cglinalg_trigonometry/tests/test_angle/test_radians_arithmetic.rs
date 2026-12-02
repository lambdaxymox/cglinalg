use approx_cmp::assert_relative_eq;
use cglinalg_trigonometry::Radians;

use core::f64;

const PI: Radians<f64> = Radians(f64::consts::PI);

#[test]
fn test_addition() {
    let angle1 = PI / 6_f64;
    let angle2 = PI / 4_f64;
    let expected = PI * 10_f64 / 24_f64;

    let result = angle1 + angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = &angle1 + angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = angle1 + &angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = &angle1 + &angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_subtraction() {
    let angle1 = PI / 6_f64;
    let angle2 = PI / 4_f64;
    let expected = -PI / 12_f64;

    let result = angle1 - angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = &angle1 - angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = angle1 - &angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = &angle1 - &angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_multiplication() {
    let angle = PI / 6_f64;
    let c = 4_f64;
    let expected = Radians(f64::consts::PI * 4_f64 / 6_f64);

    let result = angle * c;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = &angle * c;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_division() {
    let angle1 = PI / 6_f64;
    let angle2 = PI / 4_f64;
    let expected = 4_f64 / 6_f64;

    let result = angle1 / angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = &angle1 / angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = angle1 / &angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = &angle1 / &angle2;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_negation() {
    let angle = PI / 6_f64;
    let expected = -PI / 6_f64;

    let result = -angle;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);

    let result = -&angle;
    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

/// The remainder of an angle by a modulus smaller than the modulus should be
/// the same as the original angle.
///
/// That is, given an angle `angle` smaller than modulus `modulus`, `angle`
/// is congruent to itself modulo `modulus`
///
/// ```text
/// angle = angle (mod modulus).
/// ```
#[test]
fn test_remainder_less_than_modulus() {
    let angle = PI / 4_f64;
    let modulus = PI * 2_f64;
    let expected = angle;

    let result = angle % modulus;
    assert_eq!(result, expected);

    let result = &angle % modulus;
    assert_eq!(result, expected);

    let result = angle % &modulus;
    assert_eq!(result, expected);

    let result = &angle % &modulus;
    assert_eq!(result, expected);
}

/// The remainder of an angle by a modulus larger than the modulus should be
/// smaller than the modulus. That is, angles satisfy
///
/// ```text
/// For each angle > modulus, angle (mod modulus) < modulus.
/// ```
#[test]
fn test_remainder_greater_than_modulus() {
    let angle = PI * 2_f64 + PI / 4_f64;
    let modulus = PI * 2_f64;
    let expected = PI / 4_f64;

    let result = angle % modulus;
    assert_eq!(result, expected);

    let result = &angle % modulus;
    assert_eq!(result, expected);

    let result = angle % &modulus;
    assert_eq!(result, expected);

    let result = &angle % &modulus;
    assert_eq!(result, expected);
}
