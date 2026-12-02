use approx_cmp::{assert_relative_eq, assert_ulps_eq};
use cglinalg_core::{
    Normed,
    Quaternion,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Degrees,
};

#[rustfmt::skip]
#[test]
fn test_slerp_upper_right_quadrant() {
    let angle1 = Degrees(30_f64);
    let angle2 = Degrees(60_f64);
    let unit_z = Vector3::unit_z();
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );
    let q2 = Quaternion::from_parts(
        Angle::cos(angle2 / 2_f64),
        Angle::sin(angle2 / 2_f64) * unit_z,
    );
    let angle_expected = Degrees(45_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q1.slerp(&q2, 0.5_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_upper_right_quadrant1() {
    let angle1 = Degrees(20_f64);
    let angle2 = Degrees(70_f64);
    let unit_z = Vector3::unit_z();
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );
    let q2 = Quaternion::from_parts(
        Angle::cos(angle2 / 2_f64),
        Angle::sin(angle2 / 2_f64) * unit_z,
    );
    let angle_expected = Degrees(30_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q1.slerp(&q2, 0.2_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_upper_half_plane() {
    let angle1 = Degrees(30_f64);
    let angle2 = Degrees(150_f64);
    let unit_z = Vector3::unit_z();
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );
    let q2 = Quaternion::from_parts(
        Angle::cos(angle2 / 2_f64),
        Angle::sin(angle2 / 2_f64) * unit_z,
    );
    let angle_expected = Degrees(90_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q1.slerp(&q2, 0.5_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_negative_dot_product() {
    let angle1 = Degrees(30_f64);
    let angle2 = Degrees(240_f64);
    let unit_z = Vector3::unit_z();
    let q1 = Quaternion::from_parts(
        Angle::cos(angle1 / 2_f64),
        Angle::sin(angle1 / 2_f64) * unit_z,
    );
    let q2 = Quaternion::from_parts(
        Angle::cos(angle2 / 2_f64),
        Angle::sin(angle2 / 2_f64) * unit_z,
    );
    let angle_expected = Degrees(315_f64);
    let expected = Quaternion::from_parts(
        Angle::cos(angle_expected / 2_f64),
        Angle::sin(angle_expected / 2_f64) * unit_z,
    );
    let result = q1.slerp(&q2, 0.5_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_endpoints0() {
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

    // The slerp function can produce either the starting quaternion
    // or its negation at 0. Both quaternions produce the same rotation.
    let expected1 = q0;
    let expected2 = -q0;
    let result = q0.slerp(&q1, 0_f64);

    assert!(result == expected1 || result == expected2);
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

    let expected = q1;
    let result = q0.slerp(&q1, 1_f64);

    assert_eq!(result, expected);
}

#[test]
fn test_slerp_xy_plane_z_axis_slerp_x_axis_to_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_xy_plane_z_axis_slerp_y_axis_to_x_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_xy_plane_z_axis_slerp_y_axis_to_minus_x_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, 1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_x_axis_to_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, 1_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_x_axis_to_minus_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64,  0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, -1_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_y_axis_to_minus_x_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64, -1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64,  0_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_xy_plane_z_axis_slerp_minus_y_axis_to_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64,  0_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_xy_plane_z_axis_slerp_x_axis_to_minus_y_axis() {
    let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64,  0_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert!(q0.dot(&q1) >= 0_f64);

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

#[test]
fn test_slerp_quaternion1_01() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_02() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_03() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_04() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_05() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_06() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_07() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_08() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_09() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_10() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_11() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_12() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_13() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_14() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_15() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion1_16() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_01() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_02() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_03() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_04() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_05() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_06() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_07() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_08() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        -Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        -Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_09() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_10() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_11() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_12() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new( 1_f64 / f64::sqrt(3_f64), 0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_13() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_14() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), 0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_15() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion2_16() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64, -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), 0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_01() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_02() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_03() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_04() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_05() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_06() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_07() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_08() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_09() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_10() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_11() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_12() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_13() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_14() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_15() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion3_16() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_interpolation1() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64,         -1_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64)))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_interpolation2() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64)))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_interpolation3() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, -1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64)))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_interpolation4() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, -1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64)))),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_interpolation5() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_interpolation6() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled01() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled02() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled03() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled04() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled05() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -1_f64 / f64::sqrt(6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled06() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -1_f64 / f64::sqrt(6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled07() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64),  -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled08() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64),  -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled09() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = -unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled10() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = -unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled11() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = -unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled12() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = -unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64), -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled13() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled14() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled15() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion_scaled16() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_near_antipode1() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64 + epsilon, 1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(-q0, q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_slerp_near_antipode2() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64 - epsilon,  1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64,           -1_f64));

        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(-q0, q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_slerp_near_antipode3() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 + epsilon, 0_f64,  1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           0_f64, -1_f64));

        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(-q0, q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_slerp_near_antipode4() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 - epsilon, 0_f64,  1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           0_f64, -1_f64));

        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(-q0, q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_slerp_near_antipode5() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 + epsilon,  1_f64, 0_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           -1_f64, 0_f64));

        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(-q0, q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_slerp_near_antipode6() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 - epsilon,  1_f64, 0_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           -1_f64, 0_f64));

        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(-q0, q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_slerp_quaternion4_01() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_02() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_03() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_04() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_05() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_06() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_07() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_08() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_09() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_10() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_11() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_12() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_13() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_14() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_15() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_16() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_17() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_18() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_19() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_20() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_21() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_22() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_23() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_slerp_quaternion4_24() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = -q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
