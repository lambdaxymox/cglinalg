use approx_cmp::assert_relative_eq;
use cglinalg_core::Quaternion;

use core::f64;

#[test]
fn test_quaternion_with_zero_exponent_is_one() {
    let q = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);
    let exponent = 0_f64;
    let expected = Quaternion::<f64>::identity();
    let result = q.powf(exponent);

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_with_one_exponent_is_quaternion() {
    let q = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);
    let exponent = 1_f64;
    let expected = q;
    let result = q.powf(exponent);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_power1() {
    let i = Quaternion::<f64>::unit_x();
    let exponent = 2_f64;
    let expected = Quaternion::new(-1_f64, 0_f64, 0_f64, 0_f64);
    let result = i.powf(exponent);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_power2() {
    let j = Quaternion::<f64>::unit_y();
    let exponent = 2_f64;
    let expected = Quaternion::new(-1_f64, 0_f64, 0_f64, 0_f64);
    let result = j.powf(exponent);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_power3() {
    let k = Quaternion::<f64>::unit_z();
    let exponent = 2_f64;
    let expected = Quaternion::new(-1_f64, 0_f64, 0_f64, 0_f64);
    let result = k.powf(exponent);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
