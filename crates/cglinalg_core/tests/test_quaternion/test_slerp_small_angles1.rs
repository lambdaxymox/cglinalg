use approx_cmp::{
    assert_relative_eq,
    assert_ulps_eq,
};
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

#[rustfmt::skip]
fn run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta: f64) {
    let cos_theta0 = f64::cos(-delta_theta);
    let sin_theta0 = f64::sin(-delta_theta);
    let cos_theta1 = f64::cos(delta_theta);
    let sin_theta1 = f64::sin(delta_theta);

    let q0 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta0, sin_theta0, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta1, sin_theta1, 0_f64));
    let expected_dot = f64::cos(2_f64 * delta_theta);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), expected_dot, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
fn run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta: f64) {
    let cos_theta0 = f64::cos(f64::consts::FRAC_PI_2 - delta_theta);
    let sin_theta0 = f64::sin(f64::consts::FRAC_PI_2 - delta_theta);
    let cos_theta1 = f64::cos(f64::consts::FRAC_PI_2 + delta_theta);
    let sin_theta1 = f64::sin(f64::consts::FRAC_PI_2 + delta_theta);

    let q0 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta0, sin_theta0, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta1, sin_theta1, 0_f64));
    let expected_dot = f64::cos(2_f64 * delta_theta);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), expected_dot, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
fn run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta: f64) {
    let cos_theta0 = f64::cos(f64::consts::PI - delta_theta);
    let sin_theta0 = f64::sin(f64::consts::PI - delta_theta);
    let cos_theta1 = f64::cos(f64::consts::PI + delta_theta);
    let sin_theta1 = f64::sin(f64::consts::PI + delta_theta);

    let q0 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta0, sin_theta0, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta1, sin_theta1, 0_f64));
    let expected_dot = f64::cos(2_f64 * delta_theta);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), expected_dot, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
fn run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta: f64) {
    let cos_theta0 = f64::cos(3_f64 * f64::consts::FRAC_PI_2 - delta_theta);
    let sin_theta0 = f64::sin(3_f64 * f64::consts::FRAC_PI_2 - delta_theta);
    let cos_theta1 = f64::cos(3_f64 * f64::consts::FRAC_PI_2 + delta_theta);
    let sin_theta1 = f64::sin(3_f64 * f64::consts::FRAC_PI_2 + delta_theta);

    let q0 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta0, sin_theta0, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(cos_theta1, sin_theta1, 0_f64));
    let expected_dot = f64::cos(2_f64 * delta_theta);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), expected_dot, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane1() {
    let delta_theta = f64::consts::PI / 360_f64;

    run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane2() {
    let delta_theta = f64::consts::PI / 720_f64;

    run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane3() {
    let delta_theta = f64::consts::PI / 3600_f64;

    run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane4() {
    let delta_theta = f64::consts::PI / 36000_f64;

    run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane5() {
    let delta_theta = f64::consts::PI / 360000_f64;

    run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane6() {
    let delta_theta = f64::consts::PI / 3600000_f64;

    run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane7() {
    let delta_theta = f64::consts::PI / 36000000_f64;

    run_test_slerp_quaternion_small_angles_xy_plane_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_y_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_x_axis(delta_theta);
    run_test_slerp_quaternion_small_angles_xy_plane_minus_y_axis(delta_theta);
}
