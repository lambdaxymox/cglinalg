use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

#[test]
fn test_square_root_pure_quaternion() {
    let qv = Vector3::new(2_f64, -2_f64, 1_f64);
    let q = Quaternion::from_parts(0_f64, qv);
    let expected = Quaternion::from_parts(3_f64, qv) * (1_f64 / f64::sqrt(6_f64));
    let result = q.sqrt();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_square_root_pure_unit_vectors1() {
    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    let sqrt_unit_x = Quaternion::new(1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64);
    let sqrt_unit_y = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64);
    let sqrt_unit_z = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64));

    assert_relative_eq!(unit_x.sqrt(), sqrt_unit_x, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_y.sqrt(), sqrt_unit_y, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_z.sqrt(), sqrt_unit_z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_square_root_pure_unit_vectors2() {
    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    let sqrt_minus_unit_x = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64);
    let sqrt_minus_unit_y = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64);
    let sqrt_minus_unit_z = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64));

    assert_relative_eq!((-unit_x).sqrt(), sqrt_minus_unit_x, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_y).sqrt(), sqrt_minus_unit_y, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_z).sqrt(), sqrt_minus_unit_z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
