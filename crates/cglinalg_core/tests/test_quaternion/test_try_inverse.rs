use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[test]
fn test_try_inverse_zero() {
    let zero: Quaternion<f64> = Quaternion::zero();

    assert_eq!(zero.try_inverse(), None);
}

#[test]
fn test_try_inverse_identity() {
    let identity: Quaternion<f64> = Quaternion::identity();

    assert_eq!(identity.try_inverse(), Some(identity));
}

#[test]
fn test_try_inverse_quaternion_real1() {
    for s in 1..400 {
        let qs = s as f64;
        let quaternion = Quaternion::from_real(qs);
        let expected = Some(Quaternion::from_real(1_f64 / qs));
        let result = quaternion.try_inverse();

        assert_eq!(result, expected);
    }
}

#[test]
fn test_try_inverse_quaternion_real2() {
    for s in 1..400 {
        let minus_qs = -s as f64;
        let quaternion = Quaternion::from_real(minus_qs);
        let expected = Some(Quaternion::from_real(1_f64 / minus_qs));
        let result = quaternion.try_inverse();

        assert_eq!(result, expected);
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular() {
    let quaternions = [
        Quaternion::new( 1_f64, 1_f64,  1_f64,  1_f64),
        Quaternion::new( 1_f64, 2_f64, -1_f64,  0_f64),
        Quaternion::new( 2_f64, 1_f64,  1_f64,  1_f64),
        Quaternion::new( 3_f64, 2_f64,  0_f64,  5_f64),
        Quaternion::new(-2_f64, 1_f64,  4_f64, -1_f64),
        Quaternion::new( 5_f64, 3_f64,  1_f64,  1_f64),
        Quaternion::new( 1_f64, 2_f64,  3_f64,  4_f64),
        Quaternion::new( 2_f64, 2_f64,  2_f64,  2_f64),
        Quaternion::new( 3_f64, 3_f64, -3_f64,  3_f64),
        Quaternion::new( 4_f64, 3_f64,  2_f64,  1_f64),
    ];
    let expected_inverses = [
        Quaternion::new( 1_f64 / 4_f64,  -1_f64 / 4_f64,  -1_f64 / 4_f64,  -1_f64 / 4_f64),
        Quaternion::new( 1_f64 / 6_f64,  -1_f64 / 3_f64,   1_f64 / 6_f64,   0_f64),
        Quaternion::new( 2_f64 / 7_f64,  -1_f64 / 7_f64,  -1_f64 / 7_f64,  -1_f64 / 7_f64),
        Quaternion::new( 3_f64 / 38_f64, -1_f64 / 19_f64,  0_f64,          -5_f64 / 38_f64),
        Quaternion::new(-1_f64 / 11_f64, -1_f64 / 22_f64, -2_f64 / 11_f64,  1_f64 / 22_f64),
        Quaternion::new( 5_f64 / 36_f64, -1_f64 / 12_f64, -1_f64 / 36_f64, -1_f64 / 36_f64),
        Quaternion::new( 1_f64 / 30_f64, -1_f64 / 15_f64, -1_f64 / 10_f64, -2_f64 / 15_f64),
        Quaternion::new( 1_f64 / 8_f64,  -1_f64 / 8_f64,  -1_f64 / 8_f64,  -1_f64 / 8_f64),
        Quaternion::new( 1_f64 / 12_f64, -1_f64 / 12_f64,  1_f64 / 12_f64, -1_f64 / 12_f64),
        Quaternion::new( 2_f64 / 15_f64, -1_f64 / 10_f64, -1_f64 / 15_f64, -1_f64 / 30_f64),
    ];
    let identity = Quaternion::identity();

    for i in 0..quaternions.len() {
        let quaternion = quaternions[i];
        let expected = expected_inverses[i];
        let result = quaternion.try_inverse().unwrap();

        assert_eq!(result, expected);
        assert_relative_eq!(quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(expected * quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_polar1() {
    let pi = f64::consts::PI;
    let identity = Quaternion::identity();
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    let axes = [
        Unit::from_value( Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value( Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value( Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(0_f64),
        Radians(pi / 16_f64),          Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 16_f64),  Radians(9_f64 * pi / 16_f64),  Radians(11_f64 * pi / 16_f64),
        Radians(13_f64 * pi / 16_f64), Radians(15_f64 * pi / 16_f64),
        Radians(pi / 12_f64),          Radians(5_f64 * pi / 12_f64),  Radians(7_f64 * pi / 12_f64),
        Radians(11_f64 * pi / 12_f64),
        Radians(pi / 8_f64),           Radians(3_f64 * pi / 8_f64),   Radians(5_f64 * pi / 8_f64),
        Radians(7_f64 * pi / 8_f64),
        Radians(pi / 6_f64),           Radians(5_f64 * pi / 6_f64),
        Radians(pi / 4_f64),           Radians(3_f64 * pi / 4_f64),
        Radians(pi / 3_f64),           Radians(2_f64 * pi / 3_f64),
        Radians(pi / 2_f64),
        Radians(pi),
    ];

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            for scale in scales.iter().copied() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angle, axis);
                let expected = Quaternion::from_polar_decomposition(1_f64 / scale, -angle, axis);
                let result = quaternion.try_inverse().unwrap();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

                assert_relative_eq!(expected * quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(result * quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_polar2() {
    let pi = f64::consts::PI;
    let identity = Quaternion::identity();
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    let axes = [
        Unit::from_value( Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value( Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value( Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(0_f64),
        Radians(17_f64 * pi / 16_f64), Radians(19_f64 * pi / 16_f64), Radians(21_f64 * pi / 16_f64),
        Radians(23_f64 * pi / 16_f64), Radians(25_f64 * pi / 16_f64), Radians(27_f64 * pi / 16_f64),
        Radians(29_f64 * pi / 16_f64), Radians(31_f64 * pi / 16_f64),
        Radians(13_f64 * pi / 12_f64), Radians(17_f64 * pi / 12_f64), Radians(19_f64 * pi / 12_f64),
        Radians(23_f64 * pi / 12_f64),
        Radians(9_f64 * pi / 8_f64),   Radians(11_f64 * pi / 8_f64),  Radians(13_f64 * pi / 8_f64),
        Radians(15_f64 * pi / 8_f64),
        Radians(7_f64 * pi / 6_f64),   Radians(11_f64 * pi / 6_f64),
        Radians(5_f64 * pi / 4_f64),   Radians(7_f64 * pi / 4_f64),
        Radians(4_f64 * pi / 3_f64),   Radians(5_f64 * pi / 3_f64),
        Radians(3_f64 * pi / 2_f64),
        Radians(2_f64 * pi),
    ];

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            for scale in scales.iter().copied() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angle, axis);
                let expected = Quaternion::from_polar_decomposition(1_f64 / scale, -angle, axis);
                let result = quaternion.try_inverse().unwrap();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

                assert_relative_eq!(expected * quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(result * quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}
