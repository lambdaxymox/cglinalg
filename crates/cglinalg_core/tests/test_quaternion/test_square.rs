use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

#[test]
fn test_square_pure_quaternion() {
    let modulus = f64::sqrt(14_f64);
    let vector = Vector3::new(2_f64, -1_f64, 3_f64) / modulus;
    let q = Quaternion::from_pure(vector);
    let expected = Quaternion::from_real(-1_f64);
    let result = q.squared();

    assert_eq!(result, expected);
}

#[test]
fn test_square_real_quaternion() {
    let q = Quaternion::from_real(-1_f64);
    let unit_scalar: Quaternion<f64> = Quaternion::unit_s();
    let unit_x: Quaternion<f64> = Quaternion::unit_x();
    let unit_y: Quaternion<f64> = Quaternion::unit_y();
    let unit_z: Quaternion<f64> = Quaternion::unit_z();

    assert_eq!(unit_x * unit_x, q);
    assert_eq!(unit_y * unit_y, q);
    assert_eq!(unit_z * unit_z, q);
    assert_ne!(unit_scalar * unit_scalar, q);
}

#[test]
fn test_square_unit_x() {
    let i: Quaternion<f64> = Quaternion::unit_x();
    let minus_one = Quaternion::from_real(-1_f64);

    assert_eq!(i.squared(), minus_one);
    assert_eq!((-i).squared(), minus_one);
}

#[test]
fn test_square_quaternions_one_unit_two_sphere_xy_plane() {
    let q = Quaternion::from_real(-1_f64);
    let pi_over_eight = f64::consts::FRAC_PI_8;
    for i in 0..64 {
        let angle = (i as f64) * pi_over_eight;
        let cos_angle = angle.cos();
        let sin_angle = angle.sin();
        let vector = Vector3::new(cos_angle, sin_angle, 0_f64);
        let sqrt_q = Quaternion::from_pure(vector);

        assert_relative_eq!(sqrt_q.squared(), q, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_square_quaternions_one_unit_two_sphere_yz_plane() {
    let q = Quaternion::from_real(-1_f64);
    let pi_over_eight = f64::consts::FRAC_PI_8;
    for i in 0..64 {
        let angle = (i as f64) * pi_over_eight;
        let cos_angle = angle.cos();
        let sin_angle = angle.sin();
        let vector = Vector3::new(0_f64, cos_angle, sin_angle);
        let sqrt_q = Quaternion::from_pure(vector);

        assert_relative_eq!(sqrt_q.squared(), q, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_square_quaternions_one_unit_two_sphere_zx_plane() {
    let q = Quaternion::from_real(-1_f64);
    let pi_over_eight = f64::consts::FRAC_PI_8;
    for i in 0..64 {
        let angle = (i as f64) * pi_over_eight;
        let cos_angle = angle.cos();
        let sin_angle = angle.sin();
        let vector = Vector3::new(cos_angle, 0_f64, sin_angle);
        let sqrt_q = Quaternion::from_pure(vector);

        assert_relative_eq!(sqrt_q.squared(), q, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}
