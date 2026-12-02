use approx_cmp::assert_relative_eq;
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

use core::f64;

#[test]
fn test_full_turn() {
    let expected = Radians(2_f64 * f64::consts::PI);
    let result = Radians::full_turn();

    assert_eq!(result, expected);
}

#[test]
fn test_sin() {
    let expected = 1_f64 / 2_f64;
    let result = Radians(f64::consts::PI / 6_f64).sin();

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_cos() {
    let expected = f64::sqrt(3_f64) / 2_f64;
    let result = Radians(f64::consts::PI / 6_f64).cos();

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_tan() {
    let expected = f64::sqrt(3_f64) / 3_f64;
    let result = Radians(f64::consts::PI / 6_f64).tan();

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_asin() {
    let expected = Radians(f64::consts::PI / 6_f64);
    let result = Radians::asin(1_f64 / 2_f64);

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_acos() {
    let expected = Radians(f64::consts::PI / 6_f64);
    let result = Radians::acos(f64::sqrt(3_f64) / 2_f64);

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_atan() {
    let expected = Radians(f64::consts::PI / 6_f64);
    let result = Radians::atan(f64::sqrt(3_f64) / 3_f64);

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_atan_of_infinity_should_be_pi_over_two() {
    let expected = Radians(f64::consts::FRAC_PI_2);
    let result = Radians::atan(<f64>::INFINITY);

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_sin_cos() {
    let angle = Radians(f64::consts::PI / 6_f64);
    let expected = (angle.sin(), angle.cos());
    let result = angle.sin_cos();

    assert_eq!(result, expected);
}

#[test]
fn test_full_turn_div_2() {
    let expected = Radians(2_f64 * f64::consts::PI / 2_f64);
    let result = Radians::full_turn_div_2();

    assert_eq!(result, expected);
}

#[test]
fn test_full_turn_div_4() {
    let expected = Radians(2_f64 * f64::consts::PI / 4_f64);
    let result = Radians::full_turn_div_4();

    assert_eq!(result, expected);
}

#[test]
fn test_full_turn_div_6() {
    let expected = Radians(2_f64 * f64::consts::PI / 6_f64);
    let result = Radians::full_turn_div_6();

    assert_eq!(result, expected);
}

#[test]
fn test_full_turn_div_8() {
    let expected = Radians(2_f64 * f64::consts::PI / 8_f64);
    let result = Radians::full_turn_div_8();

    assert_eq!(result, expected);
}

#[test]
fn test_normalize() {
    let angle = Radians::full_turn() + Radians(f64::consts::PI / 4_f64);
    let expected = Radians(f64::consts::PI / 4_f64);
    let result = angle.normalize();

    assert_eq!(result, expected);
}

#[test]
fn test_normalize_signed() {
    let angle = Radians::full_turn() + Radians(f64::consts::PI / 4_f64);
    let expected = Radians(f64::consts::PI / 4_f64);
    let result = angle.normalize_signed();

    assert_eq!(result, expected);
}

#[test]
fn test_opposite() {
    let angle = Radians(f64::consts::PI / 4_f64);
    let expected = Radians(5_f64 * f64::consts::PI / 4_f64);
    let result = angle.opposite();

    assert_eq!(result, expected);
}

#[test]
fn test_bisect() {
    let angle1 = Radians(0_f64);
    let angle2 = Radians(f64::consts::PI / 2_f64);
    let expected = Radians(f64::consts::PI / 4_f64);
    let result = angle1.bisect(angle2);

    assert_eq!(result, expected);
}

#[test]
fn test_csc() {
    let expected = 2_f64;
    let result = Radians(f64::consts::PI / 6_f64).csc();

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_cot() {
    let expected = 3_f64 / f64::sqrt(3_f64);
    let result = Radians(f64::consts::PI / 6_f64).cot();

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_sec() {
    let expected = 2_f64 / f64::sqrt(3_f64);
    let result = Radians(f64::consts::PI / 6_f64).sec();

    assert_relative_eq!(result, expected, abs_diff <= 1e-10, relative <= <f64>::EPSILON);
}

#[test]
fn test_atan2_special_values() {
    let pi = Radians(f64::consts::PI);
    let negative_pi = Radians(-f64::consts::PI).tan();
    let tan_negative_pi = negative_pi.tan();
    let expected = pi;
    let result = Radians::atan2(tan_negative_pi, -1_f64);

    assert_eq!(result, expected);
}
