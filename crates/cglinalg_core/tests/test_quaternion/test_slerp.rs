use approx_cmp::{
    assert_relative_eq,
    assert_ulps_eq,
};
use cglinalg_core::{
    Quaternion,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Degrees,
};

use core::f64;

#[rustfmt::skip]
#[test]
fn test_slerp_upper_right_quadrant1() {
    let angle0 = Degrees(30_f64);
    let angle1 = Degrees(60_f64);
    let unit_z = Vector3::unit_z();
    let q0 = Quaternion::from_parts(
        Angle::cos(angle0 / 2_f64),
        Angle::sin(angle0 / 2_f64) * unit_z,
    );
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let angle_expected = Degrees(45_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q0.slerp(&q1, 0.5_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_upper_right_quadrant2() {
    let angle0 = Degrees(20_f64);
    let angle1 = Degrees(70_f64);
    let unit_z = Vector3::unit_z();
    let q0 = Quaternion::from_parts(
        Angle::cos(angle0 / 2_f64),
        Angle::sin(angle0 / 2_f64) * unit_z,
    );
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), f64::cos(5_f64 * f64::consts::PI / 36_f64), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let angle_expected = Degrees(30_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q0.slerp(&q1, 0.2_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_upper_half_plane() {
    let angle0 = Degrees(30_f64);
    let angle1 = Degrees(150_f64);
    let unit_z = Vector3::unit_z();
    let q0 = Quaternion::from_parts(
        Angle::cos(angle0 / 2_f64),
        Angle::sin(angle0 / 2_f64) * unit_z,
    );
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let angle_expected = Degrees(90_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q0.slerp(&q1, 0.5_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_negative_dot_product_flips_second_argument() {
    let angle0 = Degrees(30_f64);
    let angle1 = Degrees(240_f64);
    let unit_z = Vector3::unit_z();
    let q0 = Quaternion::from_parts(
        Angle::cos(angle0 / 2_f64),
        Angle::sin(angle0 / 2_f64) * unit_z,
    );
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    // Equivalent rotation: `Degrees(315_f64)` around the `-unit_z` axis.
    let angle_expected = Degrees(-45_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q0.slerp(&q1, 0.5_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_endpoints0() {
    let angle0 = Degrees(30_f64);
    let angle1 = Degrees(240_f64);
    let unit_z = Vector3::unit_z();
    let q0 = Quaternion::from_parts(
        Angle::cos(angle0 / 2_f64),
        Angle::sin(angle0 / 2_f64) * unit_z,
    );
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected = q0;
    let result = q0.slerp(&q1, 0_f64);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_slerp_endpoints1() {
    let angle1 = Degrees(30_f64);
    let angle2 = Degrees(240_f64);
    let unit_z = Vector3::unit_z();
    let q0 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );
    let q1 = Quaternion::from_parts(
        Angle::cos(angle2 / 2_f64),
        Angle::sin(angle2 / 2_f64) * unit_z,
    );

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected = -q1;
    let result = q0.slerp(&q1, 1_f64);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_x_axis_to_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(cos_pi_over_8, sin_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(sin_pi_over_8, cos_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_y_axis_to_x_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(sin_pi_over_8, cos_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(cos_pi_over_8, sin_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_y_axis_to_minus_x_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, 1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-sin_pi_over_8, cos_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-cos_pi_over_8, sin_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_x_axis_to_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, 1_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-cos_pi_over_8, sin_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-sin_pi_over_8, cos_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_x_axis_to_minus_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64,  0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, -1_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-cos_pi_over_8, -sin_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-sin_pi_over_8, -cos_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_y_axis_to_minus_x_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, -1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64,  0_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-sin_pi_over_8, -cos_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-cos_pi_over_8, -sin_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_y_axis_to_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64,  0_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(sin_pi_over_8, -cos_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(cos_pi_over_8, -sin_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_xy_plane_z_axis_slerp_x_axis_to_minus_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64,  0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert_eq!(q0.dot(&q1), 0_f64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(cos_pi_over_8, -sin_pi_over_8, 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(sin_pi_over_8, -cos_pi_over_8, 0_f64),
    );

    assert_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00);
    assert_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00);
    assert_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50);

    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_interpolation1() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(3_f64) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_interpolation2() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(3_f64) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_interpolation3() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(3_f64) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_interpolation4() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(3_f64) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_interpolation5() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(3_f64) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_interpolation6() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -f64::sqrt(3_f64) / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_cos_pi_over_8() {
    let expected = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let result = f64::cos(f64::consts::FRAC_PI_8);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}

#[test]
fn test_sin_pi_over_8() {
    let expected = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let result = f64::sin(f64::consts::FRAC_PI_8);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}

#[test]
fn test_cos_pi_over_12() {
    let expected = f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64;
    let result = f64::cos(f64::consts::PI / 12_f64);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}

#[test]
fn test_sin_pi_over_12() {
    let expected = f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64;
    let result = f64::sin(f64::consts::PI / 12_f64);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}
