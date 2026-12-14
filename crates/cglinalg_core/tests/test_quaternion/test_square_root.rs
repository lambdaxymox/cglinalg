use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

#[test]
fn test_square_root_zero() {
    let zero: Quaternion<f64> = Quaternion::zero();

    assert_eq!(zero.sqrt(), zero);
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

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular01() {
    let quaternion = Quaternion::new(1_f64, 1_f64,  1_f64,  1_f64);
    let expected = {
        let qs = f64::sqrt(3_f64 / 2_f64);
        let qx =  f64::sqrt(1_f64 / 6_f64);
        let qy =  f64::sqrt(1_f64 / 6_f64);
        let qz =  f64::sqrt(1_f64 / 6_f64);

        Quaternion::new(qs, qx, qy, qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular02() {
    let quaternion = Quaternion::new(1_f64, 2_f64, -1_f64, 0_f64);
    let expected = {
        let qs = f64::sqrt(f64::sqrt(6_f64)) * f64::cos(f64::atan(f64::sqrt(5_f64)) / 2_f64);
        let qx = f64::sqrt((2_f64 / 5_f64) * (f64::sqrt(6_f64) - 1_f64));
        let qy = -f64::sqrt((1_f64 / 10_f64) * (f64::sqrt(6_f64) - 1_f64));
        let qz = 0_f64;

        Quaternion::new(qs, qx, qy ,qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular03() {
    let quaternion = Quaternion::new(2_f64, 1_f64, 1_f64, 1_f64);
    let expected = {
        let qs = f64::sqrt((1_f64 / 2_f64) * (f64::sqrt(7_f64) + 2_f64));
        let qx = f64::sqrt((1_f64 / 6_f64) * (f64::sqrt(7_f64) - 2_f64));
        let qy = f64::sqrt((1_f64 / 6_f64) * (f64::sqrt(7_f64) - 2_f64));
        let qz = f64::sqrt((1_f64 / 6_f64) * (f64::sqrt(7_f64) - 2_f64));

        Quaternion::new(qs, qx, qy ,qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular04() {
    let quaternion = Quaternion::new(3_f64, 2_f64, 0_f64, 5_f64);
    let expected = {
        let qs = f64::sqrt((1_f64 / 2_f64) * (f64::sqrt(38_f64) + 3_f64));
        let qx = f64::sqrt((2_f64 / 29_f64) * (f64::sqrt(38_f64) - 3_f64));
        let qy = 0_f64;
        let qz = 5_f64 * f64::sqrt((1_f64 / 58_f64) * (f64::sqrt(38_f64) - 3_f64));

        Quaternion::new(qs, qx, qy ,qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular05() {
    fn f64_csc(this: f64) -> f64 { 1_f64 / f64::sin(this) }

    let quaternion = Quaternion::new(-2_f64, 1_f64,  4_f64, -1_f64);
    let expected = {
        let theta = (1_f64 / 2_f64) * f64::atan(3_f64 / f64::sqrt(2_f64));
        let qs =  f64::sqrt(f64::sqrt(22_f64)) * f64::sin(theta);
        let qx =  (1_f64 / (2_f64 * f64::sqrt(f64::sqrt(22_f64)))) * f64_csc(theta);
        let qy =  (2_f64 / 3_f64) * f64::sqrt(f64::sqrt(22_f64) + 2_f64);
        let qz = -(1_f64 / (2_f64 * f64::sqrt(f64::sqrt(22_f64)))) * f64_csc(theta);

        Quaternion::new(qs, qx, qy ,qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular06() {
    let quaternion = Quaternion::new(5_f64, 3_f64, 1_f64, 1_f64);
    let expected = {
        let qs = f64::sqrt(11_f64 / 2_f64);
        let qx = f64::sqrt(9_f64 / 22_f64);
        let qy = f64::sqrt(1_f64 / 22_f64);
        let qz = f64::sqrt(1_f64 / 22_f64);

        Quaternion::new(qs, qx, qy, qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular07() {
    let quaternion = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);
    let expected = {
        let qs = f64::sqrt(f64::sqrt(30_f64)) * f64::cos(f64::atan(f64::sqrt(29_f64)) / 2_f64);
        let qx = f64::sqrt((2_f64 / 29_f64) * (f64::sqrt(30_f64) - 1_f64));
        let qy = 3_f64 * f64::sqrt((1_f64 / 58_f64) * (f64::sqrt(30_f64) - 1_f64));
        let qz = 2_f64 * f64::sqrt((2_f64 / 29_f64) * (f64::sqrt(30_f64) - 1_f64));

        Quaternion::new(qs, qx, qy, qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular08() {
    let quaternion = Quaternion::new(2_f64, 2_f64, 2_f64, 2_f64);
    let expected = {
        let qs = f64::sqrt(3_f64);
        let qx = 1_f64 / f64::sqrt(3_f64);
        let qy = 1_f64 / f64::sqrt(3_f64);
        let qz = 1_f64 / f64::sqrt(3_f64);

        Quaternion::new(qs, qx, qy, qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular09() {
    let quaternion = Quaternion::new(3_f64, 3_f64, -3_f64, 3_f64);
    let expected = {
        let qs =  3_f64 / f64::sqrt(2_f64);
        let qx =  1_f64 / f64::sqrt(2_f64);
        let qy = -1_f64 / f64::sqrt(2_f64);
        let qz =  1_f64 / f64::sqrt(2_f64);

        Quaternion::new(qs, qx, qy, qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_sqrt_rectangular10() {
    let quaternion = Quaternion::new(4_f64, 3_f64, 2_f64, 1_f64);
    let expected = {
        let qs = f64::sqrt(2_f64 + f64::sqrt(15_f64 / 2_f64));
        let qx = (3_f64 / 2_f64) * f64::sqrt((1_f64 / 7_f64) * (f64::sqrt(30_f64) - 4_f64));
        let qy = f64::sqrt((1_f64 / 7_f64) * (f64::sqrt(30_f64) - 4_f64));
        let qz = (1_f64 / 2_f64) * f64::sqrt((1_f64 / 7_f64) * (f64::sqrt(30_f64) - 4_f64));

        Quaternion::new(qs, qx, qy, qz)
    };
    let result = quaternion.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
