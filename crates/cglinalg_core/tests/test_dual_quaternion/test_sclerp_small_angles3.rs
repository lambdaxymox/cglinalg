use approx_cmp::{
    assert_relative_eq,
    assert_ulps_eq,
};
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector3,
};

use core::f64;

#[rustfmt::skip]
fn run_test_sclerp_quaternion_small_angles_xy_plane(delta_theta: f64, max_relative: f64) {
    let cos_theta0 = f64::cos(-delta_theta / 2_f64);
    let sin_theta0 = f64::sin(-delta_theta / 2_f64);
    let cos_theta1 = f64::cos(delta_theta / 2_f64);
    let sin_theta1 = f64::sin(delta_theta / 2_f64);

    let qq0 = DualQuaternion::from_real(
        Quaternion::from_parts(cos_theta0, Vector3::new(0_f64, 0_f64, sin_theta0)),
    );
    let qq1 = DualQuaternion::from_real(
        Quaternion::from_parts(cos_theta1, Vector3::new(0_f64, 0_f64, sin_theta1)),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), f64::cos(delta_theta), abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq0.dual.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_real(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= max_relative);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= max_relative);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= max_relative);
}

#[rustfmt::skip]
fn run_test_sclerp_quaternion_small_angles_yz_plane(delta_theta: f64, max_relative: f64) {
    let cos_theta0 = f64::cos(-delta_theta / 2_f64);
    let sin_theta0 = f64::sin(-delta_theta / 2_f64);
    let cos_theta1 = f64::cos(delta_theta / 2_f64);
    let sin_theta1 = f64::sin(delta_theta / 2_f64);

    let qq0 = DualQuaternion::from_real(
        Quaternion::from_parts(cos_theta0, Vector3::new(sin_theta0, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_real(
        Quaternion::from_parts(cos_theta1, Vector3::new(sin_theta1, 0_f64, 0_f64)),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), f64::cos(delta_theta), abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq0.dual.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_real(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= max_relative);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= max_relative);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= max_relative);
}

#[rustfmt::skip]
fn run_test_sclerp_quaternion_small_angles_zx_plane(delta_theta: f64, max_relative: f64) {
    let cos_theta0 = f64::cos(-delta_theta / 2_f64);
    let sin_theta0 = f64::sin(-delta_theta / 2_f64);
    let cos_theta1 = f64::cos(delta_theta / 2_f64);
    let sin_theta1 = f64::sin(delta_theta / 2_f64);

    let qq0 = DualQuaternion::from_real(
        Quaternion::from_parts(cos_theta0, Vector3::new(0_f64, sin_theta0, 0_f64)),
    );
    let qq1 = DualQuaternion::from_real(
        Quaternion::from_parts(cos_theta1, Vector3::new(0_f64, sin_theta1, 0_f64)),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), f64::cos(delta_theta), abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq0.dual.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_real(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= max_relative);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= max_relative);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= max_relative);
}

#[test]
fn test_sclerp_quaternion_small_angles_xy_plane() {
    run_test_sclerp_quaternion_small_angles_xy_plane(f64::consts::PI / 360_f64, 1e-4);
    run_test_sclerp_quaternion_small_angles_xy_plane(f64::consts::PI / 720_f64, 1e-4);
    run_test_sclerp_quaternion_small_angles_xy_plane(f64::consts::PI / 3600_f64, 1e-6);
    run_test_sclerp_quaternion_small_angles_xy_plane(f64::consts::PI / 36000_f64, 1e-8);
    run_test_sclerp_quaternion_small_angles_xy_plane(f64::consts::PI / 360000_f64, <f64>::EPSILON);
    run_test_sclerp_quaternion_small_angles_xy_plane(f64::consts::PI / 3600000_f64, <f64>::EPSILON);
    run_test_sclerp_quaternion_small_angles_xy_plane(f64::consts::PI / 36000000_f64, <f64>::EPSILON);
}

#[test]
fn test_sclerp_quaternion_small_angles_yz_plane() {
    run_test_sclerp_quaternion_small_angles_yz_plane(f64::consts::PI / 360_f64, 1e-4);
    run_test_sclerp_quaternion_small_angles_yz_plane(f64::consts::PI / 720_f64, 1e-4);
    run_test_sclerp_quaternion_small_angles_yz_plane(f64::consts::PI / 3600_f64, 1e-6);
    run_test_sclerp_quaternion_small_angles_yz_plane(f64::consts::PI / 36000_f64, 1e-8);
    run_test_sclerp_quaternion_small_angles_yz_plane(f64::consts::PI / 360000_f64, <f64>::EPSILON);
    run_test_sclerp_quaternion_small_angles_yz_plane(f64::consts::PI / 3600000_f64, <f64>::EPSILON);
    run_test_sclerp_quaternion_small_angles_yz_plane(f64::consts::PI / 36000000_f64, <f64>::EPSILON);
}

#[test]
fn test_sclerp_quaternion_small_angles_zx_plane() {
    run_test_sclerp_quaternion_small_angles_zx_plane(f64::consts::PI / 360_f64, 1e-4);
    run_test_sclerp_quaternion_small_angles_zx_plane(f64::consts::PI / 720_f64, 1e-4);
    run_test_sclerp_quaternion_small_angles_zx_plane(f64::consts::PI / 3600_f64, 1e-6);
    run_test_sclerp_quaternion_small_angles_zx_plane(f64::consts::PI / 36000_f64, 1e-8);
    run_test_sclerp_quaternion_small_angles_zx_plane(f64::consts::PI / 360000_f64, <f64>::EPSILON);
    run_test_sclerp_quaternion_small_angles_zx_plane(f64::consts::PI / 3600000_f64, <f64>::EPSILON);
    run_test_sclerp_quaternion_small_angles_zx_plane(f64::consts::PI / 36000000_f64, <f64>::EPSILON);
}
