use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

#[test]
fn test_square_root_zero() {
    let zero: Quaternion<f64> = Quaternion::zero();

    assert_eq!(zero.sqrt(), zero);
}

#[test]
fn test_square_root_real_quaternion1() {
    let scalar_part = 2_f64;
    let scalar = Quaternion::from_real(scalar_part);
    let expected = Quaternion::from_real(f64::sqrt(scalar_part));
    let result = scalar.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_real_quaternion2() {
    let scalar_part = -2_f64;
    let scalar = Quaternion::from_real(scalar_part);
    let sqrt_scalar = scalar.sqrt();

    assert_relative_eq!(
        sqrt_scalar * sqrt_scalar,
        scalar,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_square_root_pure_quaternion() {
    let qv = Vector3::new(2_f64, -2_f64, 1_f64);
    let q = Quaternion::from_parts(0_f64, qv);
    let expected = Quaternion::from_parts(3_f64, qv) * (1_f64 / f64::sqrt(6_f64));
    let result = q.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_quaternion1() {
    let q = Quaternion::new(2_f64, 3_f64, 0_f64, 0_f64);
    let cos_angle_over_two_squared = (2_f64 + f64::sqrt(13_f64)) / (2_f64 * f64::sqrt(13_f64));
    let cos_angle_over_two = f64::sqrt(cos_angle_over_two_squared);
    let sin_angle_over_two_squared = 1_f64 - cos_angle_over_two_squared;
    let sin_angle_over_two = f64::sqrt(sin_angle_over_two_squared);
    let sqrt_norm_q = f64::sqrt(q.norm());
    let expected_s = sqrt_norm_q * cos_angle_over_two;
    let expected_v = sqrt_norm_q * sin_angle_over_two * Vector3::unit_x();
    let expected = Quaternion::from_parts(expected_s, expected_v);
    let result = q.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_quaternion2() {
    let q = Quaternion::new(2_f64, 0_f64, 3_f64, 0_f64);
    let cos_angle_over_two_squared = (2_f64 + f64::sqrt(13_f64)) / (2_f64 * f64::sqrt(13_f64));
    let cos_angle_over_two = f64::sqrt(cos_angle_over_two_squared);
    let sin_angle_over_two_squared = 1_f64 - cos_angle_over_two_squared;
    let sin_angle_over_two = f64::sqrt(sin_angle_over_two_squared);
    let sqrt_norm_q = f64::sqrt(q.norm());
    let expected_s = sqrt_norm_q * cos_angle_over_two;
    let expected_v = sqrt_norm_q * sin_angle_over_two * Vector3::unit_y();
    let expected = Quaternion::from_parts(expected_s, expected_v);
    let result = q.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_quaternion3() {
    let quaternion = Quaternion::new(2_f64, 0_f64, 0_f64, 3_f64);
    let cos_angle_over_two_squared = (2_f64 + f64::sqrt(13_f64)) / (2_f64 * f64::sqrt(13_f64));
    let cos_angle_over_two = f64::sqrt(cos_angle_over_two_squared);
    let sin_angle_over_two_squared = 1_f64 - cos_angle_over_two_squared;
    let sin_angle_over_two = f64::sqrt(sin_angle_over_two_squared);
    let sqrt_norm_q = f64::sqrt(quaternion.norm());
    let expected_s = sqrt_norm_q * cos_angle_over_two;
    let expected_v = sqrt_norm_q * sin_angle_over_two * Vector3::unit_z();
    let expected = Quaternion::from_parts(expected_s, expected_v);
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_square_root_quaternion4() {
    let scalar = 1_f64;
    let vector = Vector3::new(2_f64, 3_f64, 4_f64);
    let quaternion = Quaternion::from_parts(scalar, vector);
    let norm_q = quaternion.norm();
    let norm_qv = vector.norm();
    let cos_angle_over_two_squared = (1_f64 / 2_f64) * (1_f64 + (1_f64 / norm_q));
    let cos_angle_over_two = f64::sqrt(cos_angle_over_two_squared);
    let sin_angle_over_two_squared = 1_f64 - cos_angle_over_two_squared;
    let sin_angle_over_two = f64::sqrt(sin_angle_over_two_squared);
    let sqrt_norm_q = f64::sqrt(norm_q);
    let expected_s = sqrt_norm_q * cos_angle_over_two;
    let expected_v = sqrt_norm_q * sin_angle_over_two * (1_f64 / norm_qv) * vector;
    let expected = Quaternion::from_parts(expected_s, expected_v);
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
