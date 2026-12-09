use cglinalg_trigonometry::Degrees;

#[test]
fn test_addition() {
    let angle1 = Degrees(30_f64);
    let angle2 = Degrees(45_f64);
    let expected = Degrees(75_f64);

    let result = angle1 + angle2;
    assert_eq!(result, expected);

    let result = &angle1 + angle2;
    assert_eq!(result, expected);

    let result = angle1 + &angle2;
    assert_eq!(result, expected);

    let result = &angle1 + &angle2;
    assert_eq!(result, expected);
}

#[test]
fn test_subtraction() {
    let angle1 = Degrees(30_f64);
    let angle2 = Degrees(45_f64);
    let expected = Degrees(-15_f64);

    let result = angle1 - angle2;
    assert_eq!(result, expected);

    let result = &angle1 - angle2;
    assert_eq!(result, expected);

    let result = angle1 - &angle2;
    assert_eq!(result, expected);

    let result = &angle1 - &angle2;
    assert_eq!(result, expected);
}

#[test]
fn test_multiplication() {
    let angle = Degrees(30_f64);
    let c = 45_f64;
    let expected = Degrees(30_f64 * 45_f64);

    let result = angle * c;
    assert_eq!(result, expected);

    let result = &angle * c;
    assert_eq!(result, expected);
}

#[test]
fn test_division() {
    let angle1 = Degrees(30_f64);
    let angle2 = Degrees(45_f64);
    let expected = 30_f64 / 45_f64;

    let result = angle1 / angle2;
    assert_eq!(result, expected);

    let result = &angle1 / angle2;
    assert_eq!(result, expected);

    let result = angle1 / &angle2;
    assert_eq!(result, expected);

    let result = &angle1 / &angle2;
    assert_eq!(result, expected);
}

#[test]
fn test_negation() {
    let angle = Degrees(30_f64);
    let expected = Degrees(-30_f64);

    let result = -angle;
    assert_eq!(result, expected);

    let result = -&angle;
    assert_eq!(result, expected)
}

/// The remainder of an angle by a modulus smaller than the modulus should be
/// the same as the original angle. That is, angles satisfy
///
/// ```text
/// For each angle smaller than modulus angle is congruent to itself modulo modulus.
/// ```
///
/// That is,
///
/// ```text
/// For each angle < modulus, angle = angle (mod modulus).
/// ```
#[test]
fn test_remainder_less_than_modulus() {
    let angle = Degrees(45_f64);
    let modulus = Degrees(360_f64);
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
    let angle = Degrees(405_f64);
    let modulus = Degrees(360_f64);
    let expected = Degrees(45_f64);

    let result = angle % modulus;
    assert_eq!(result, expected);

    let result = &angle % modulus;
    assert_eq!(result, expected);

    let result = angle % &modulus;
    assert_eq!(result, expected);

    let result = &angle % &modulus;
    assert_eq!(result, expected);
}
