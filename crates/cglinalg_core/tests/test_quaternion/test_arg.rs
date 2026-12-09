use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[test]
fn test_quaternion_arg() {
    let q = Quaternion::new(0_f64, 1_f64, 1_f64, 1_f64);
    let expected = f64::consts::FRAC_PI_2;
    let result = q.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_arg1() {
    let q = Quaternion::new(1_f64, 2_f64, -1_f64, 0_f64);
    let expected = f64::acos(f64::sqrt(6_f64) / 6_f64);
    let result = q.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_arg2() {
    let angle = Radians(0_f64);
    let axis = Unit::from_value(Vector3::unit_z());
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = 0_f64;
    let result = quaternion.arg();

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_arg3() {
    let angle = Radians(f64::consts::FRAC_PI_2);
    let axis = Unit::from_value(Vector3::unit_z());
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = f64::consts::FRAC_PI_4;
    let result = quaternion.arg();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_arg4() {
    let angle = Radians(f64::consts::PI);
    let axis = Unit::from_value(Vector3::unit_z());
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = f64::consts::FRAC_PI_2;
    let result = quaternion.arg();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_arg5() {
    let angle = Radians(-f64::consts::FRAC_PI_2);
    let axis = Unit::from_value(Vector3::unit_z());
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = f64::consts::FRAC_PI_4;
    let result = quaternion.arg();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_arg6() {
    let angle = Radians(-f64::consts::PI);
    let axis = Unit::from_value(Vector3::unit_z());
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = f64::consts::FRAC_PI_2;
    let result = quaternion.arg();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_arg_branches() {
    let angle = Radians(f64::consts::FRAC_PI_4);
    let axis = Unit::from_value(Vector3::unit_z());
    let q = Quaternion::from_axis_angle(&axis, angle);

    // The principal argument is half of the angle of rotation.
    let principal_arg_q = q.arg();

    assert_relative_eq!(
        principal_arg_q,
        f64::consts::FRAC_PI_8,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );

    for k in 0..100 {
        let _k = k as f64;
        let arg_plus_2k_pi = principal_arg_q + 2_f64 * f64::consts::PI * _k;
        let angle_new_q = Radians(2_f64 * arg_plus_2k_pi);
        let new_q = Quaternion::from_axis_angle(&axis, angle_new_q);
        let expected = principal_arg_q;
        let result = new_q.arg();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}
