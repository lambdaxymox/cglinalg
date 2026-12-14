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
fn run_test_slerp_quaternion_small_angles_xy_plane(delta_theta: f64) {
    let cos_theta0 = f64::cos(-delta_theta / 2_f64);
    let sin_theta0 = f64::sin(-delta_theta / 2_f64);
    let cos_theta1 = f64::cos(delta_theta / 2_f64);
    let sin_theta1 = f64::sin(delta_theta / 2_f64);

    let q0 = Quaternion::from_parts(cos_theta0, Vector3::new(0_f64, 0_f64, sin_theta0));
    let q1 = Quaternion::from_parts(cos_theta1, Vector3::new(0_f64, 0_f64, sin_theta1));

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), f64::cos(delta_theta), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
fn run_test_slerp_quaternion_small_angles_yz_plane(delta_theta: f64) {
    let cos_theta0 = f64::cos(-delta_theta / 2_f64);
    let sin_theta0 = f64::sin(-delta_theta / 2_f64);
    let cos_theta1 = f64::cos(delta_theta / 2_f64);
    let sin_theta1 = f64::sin(delta_theta / 2_f64);

    let q0 = Quaternion::from_parts(cos_theta0, Vector3::new(sin_theta0, 0_f64, 0_f64));
    let q1 = Quaternion::from_parts(cos_theta1, Vector3::new(sin_theta1, 0_f64, 0_f64));

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), f64::cos(delta_theta), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
fn run_test_slerp_quaternion_small_angles_zx_plane(delta_theta: f64) {
    let cos_theta0 = f64::cos(-delta_theta / 2_f64);
    let sin_theta0 = f64::sin(-delta_theta / 2_f64);
    let cos_theta1 = f64::cos(delta_theta / 2_f64);
    let sin_theta1 = f64::sin(delta_theta / 2_f64);

    let q0 = Quaternion::from_parts(cos_theta0, Vector3::new(0_f64, sin_theta0, 0_f64));
    let q1 = Quaternion::from_parts(cos_theta1, Vector3::new(0_f64, sin_theta1, 0_f64));

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), f64::cos(delta_theta), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_small_angles_xy_plane() {
    run_test_slerp_quaternion_small_angles_xy_plane(f64::consts::PI / 360_f64);
    run_test_slerp_quaternion_small_angles_xy_plane(f64::consts::PI / 720_f64);
    run_test_slerp_quaternion_small_angles_xy_plane(f64::consts::PI / 3600_f64);
    run_test_slerp_quaternion_small_angles_xy_plane(f64::consts::PI / 36000_f64);
    run_test_slerp_quaternion_small_angles_xy_plane(f64::consts::PI / 360000_f64);
    run_test_slerp_quaternion_small_angles_xy_plane(f64::consts::PI / 3600000_f64);
    run_test_slerp_quaternion_small_angles_xy_plane(f64::consts::PI / 36000000_f64);
}

#[test]
fn test_slerp_quaternion_small_angles_yz_plane() {
    run_test_slerp_quaternion_small_angles_yz_plane(f64::consts::PI / 360_f64);
    run_test_slerp_quaternion_small_angles_yz_plane(f64::consts::PI / 720_f64);
    run_test_slerp_quaternion_small_angles_yz_plane(f64::consts::PI / 3600_f64);
    run_test_slerp_quaternion_small_angles_yz_plane(f64::consts::PI / 36000_f64);
    run_test_slerp_quaternion_small_angles_yz_plane(f64::consts::PI / 360000_f64);
    run_test_slerp_quaternion_small_angles_yz_plane(f64::consts::PI / 3600000_f64);
    run_test_slerp_quaternion_small_angles_yz_plane(f64::consts::PI / 36000000_f64);
}

#[test]
fn test_slerp_quaternion_small_angles_zx_plane() {
    run_test_slerp_quaternion_small_angles_zx_plane(f64::consts::PI / 360_f64);
    run_test_slerp_quaternion_small_angles_zx_plane(f64::consts::PI / 720_f64);
    run_test_slerp_quaternion_small_angles_zx_plane(f64::consts::PI / 3600_f64);
    run_test_slerp_quaternion_small_angles_zx_plane(f64::consts::PI / 36000_f64);
    run_test_slerp_quaternion_small_angles_zx_plane(f64::consts::PI / 360000_f64);
    run_test_slerp_quaternion_small_angles_zx_plane(f64::consts::PI / 3600000_f64);
    run_test_slerp_quaternion_small_angles_zx_plane(f64::consts::PI / 36000000_f64);
}
