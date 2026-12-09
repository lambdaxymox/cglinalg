use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

#[test]
fn test_quaternion_exp_zero() {
    let zero_quat: Quaternion<f64> = Quaternion::zero();
    let one_quat: Quaternion<f64> = Quaternion::identity();
    let result = zero_quat.exp();

    assert_eq!(result, one_quat);
}

#[test]
fn test_quaternion_exp_power_times_pi() {
    let q = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);
    let sgn_qv = Quaternion::from_parts(0_f64, q.v / q.v.norm());
    let pi = f64::consts::PI;
    let expected = -Quaternion::identity();
    let result = (sgn_qv * pi).exp();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_exp_power_unit_x_times_pi_over_2() {
    let unit_x = Quaternion::unit_x();
    let pi_over_two = f64::consts::PI / 2_f64;
    let result = (unit_x * pi_over_two).exp();
    let expected = unit_x;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_exp_power_unit_y_times_pi_over_2() {
    let unit_y = Quaternion::unit_y();
    let pi_over_two = f64::consts::PI / 2_f64;
    let result = (unit_y * pi_over_two).exp();
    let expected = unit_y;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_exp_power_unit_z_times_pi_over_2() {
    let unit_z = Quaternion::unit_z();
    let pi_over_two = f64::consts::PI / 2_f64;
    let result = (unit_z * pi_over_two).exp();
    let expected = unit_z;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_exp_power_times_pi_unit_scalar() {
    let qs = 3_f64;
    let q = Quaternion::new(qs, 0_f64, 0_f64, 0_f64);
    let expected = Quaternion::from_parts(qs.exp(), Vector3::zero());
    let result = q.exp();

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_exp_power_times_pi_unit_x() {
    let zero_vector = Vector3::zero();
    let unit_x = Quaternion::unit_x();
    let pi = f64::consts::PI;
    let result = (unit_x * pi).exp();
    let expected = Quaternion::from_parts(-1_f64, zero_vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_exp_power_times_pi_unit_y() {
    let zero_vector = Vector3::zero();
    let unit_y = Quaternion::unit_y();
    let pi = f64::consts::PI;
    let result = (unit_y * pi).exp();
    let expected = Quaternion::from_parts(-1_f64, zero_vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_exp_power_times_pi_unit_z() {
    let zero_vector = Vector3::zero();
    let unit_z = Quaternion::unit_z();
    let pi = f64::consts::PI;
    let result = (unit_z * pi).exp();
    let expected = Quaternion::from_parts(-1_f64, zero_vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_exp_inverse() {
    let q = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);
    let expected = Quaternion::identity();
    let result = (-q).exp() * q.exp();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_conjugate_commutes_with_exp() {
    let q = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);
    let result = q.exp().conjugate();
    let expected = q.conjugate().exp();

    assert_eq!(result, expected);
}
