use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
#[test]
fn test_from_axis_angle_preserves_axis1() {
    fn check_apply(axes: &[Unit<Vector3<f64>>], angles: &[Radians<f64>], lengths: &[f64]) {
        for axis in axes.iter() {
            for angle in angles.iter().copied() {
                for scale in lengths.iter().copied() {
                    let q = Quaternion::from_axis_angle(axis, angle);
                    let v = Quaternion::from_pure(axis.into_inner() * scale);

                    assert_relative_eq!(q *   v  * q.inverse(),  v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                    assert_relative_eq!(q * (-v) * q.inverse(), -v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                }
            }
        }
    }

    let unit_x: Vector3<f64> = Vector3::unit_x();
    let unit_y: Vector3<f64> = Vector3::unit_y();
    let unit_z: Vector3<f64> = Vector3::unit_z();

    let axes1 = [unit_x, unit_y, unit_z, -unit_x, -unit_y, -unit_z].map(Unit::from_value);
    let axes2 = [
         unit_x +  unit_y,  unit_x +  unit_z,  unit_y +  unit_z,
         unit_x + -unit_y,  unit_x + -unit_z,  unit_y + -unit_z,
        -unit_x +  unit_y, -unit_x +  unit_z, -unit_y +  unit_z,
        -unit_x + -unit_y, -unit_x + -unit_z, -unit_y + -unit_z,
    ].map(Unit::from_value);
    let axes3 = [
         unit_x +  unit_y +  unit_z,  unit_x +  unit_y + -unit_z,  unit_x + -unit_y +  unit_z,
         unit_x + -unit_y + -unit_z, -unit_x +  unit_y +  unit_z, -unit_x +  unit_y + -unit_z,
        -unit_x + -unit_y +  unit_z, -unit_x + -unit_y + -unit_z,
    ].map(Unit::from_value);
    let angles = [
        Radians(f64::consts::PI / 16_f64),        Radians(f64::consts::PI / 12_f64),        Radians(f64::consts::PI / 8_f64),
        Radians(f64::consts::PI / 6_f64),         Radians(f64::consts::PI / 4_f64),         Radians(f64::consts::PI / 2_f64),
        Radians(f64::consts::PI),                 Radians(2_f64 * f64::consts::PI),         Radians(2_f64 * f64::consts::PI),
        Radians(4_f64 * f64::consts::PI),         Radians(5_f64 * f64::consts::PI),         Radians(6_f64 * f64::consts::PI),
        Radians(2_f64 * f64::consts::PI / 3_f64), Radians(2_f64 * f64::consts::PI / 5_f64), Radians(2_f64 * f64::consts::PI / 7_f64),
        Radians(3_f64 * f64::consts::PI / 3_f64), Radians(3_f64 * f64::consts::PI / 5_f64), Radians(3_f64 * f64::consts::PI / 7_f64),
        Radians(4_f64 * f64::consts::PI / 3_f64), Radians(4_f64 * f64::consts::PI / 5_f64), Radians(4_f64 * f64::consts::PI / 7_f64),
        Radians(5_f64 * f64::consts::PI / 3_f64), Radians(5_f64 * f64::consts::PI / 5_f64), Radians(5_f64 * f64::consts::PI / 7_f64),
        Radians(6_f64 * f64::consts::PI / 3_f64), Radians(6_f64 * f64::consts::PI / 5_f64), Radians(6_f64 * f64::consts::PI / 7_f64),
    ];
    let lengths1 = [1_f64, 2_f64, 3_f64, 4_f64, 5_f64, 6_f64, 7_f64, 8_f64, 9_f64, 10_f64, 11_f64];
    let lengths2 = [
        1_f64 / 2_f64, 1_f64 / 3_f64, 1_f64 / 4_f64, 1_f64 / 5_f64,  1_f64 / 6_f64,
        1_f64 / 7_f64, 1_f64 / 8_f64, 1_f64 / 9_f64, 1_f64 / 10_f64, 1_f64 / 11_f64,
    ];

    check_apply(&axes1, &angles, &lengths1);
    check_apply(&axes1, &angles, &lengths2);
    check_apply(&axes2, &angles, &lengths1);
    check_apply(&axes2, &angles, &lengths2);
    check_apply(&axes3, &angles, &lengths1);
    check_apply(&axes3, &angles, &lengths2);
}


#[rustfmt::skip]
#[test]
fn test_from_axis_angle_preserves_axis2() {
    fn check_apply(axes: &[Unit<Vector3<f64>>], angles: &[Radians<f64>], lengths: &[f64]) {
        for axis in axes.iter() {
            for angle in angles.iter().copied() {
                for scale in lengths.iter().copied() {
                    let q = Quaternion::from_axis_angle(axis, angle);
                    let v = Quaternion::from_pure(axis.into_inner() * scale);

                    assert_relative_eq!(q *   v  * q.inverse(),  v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                    assert_relative_eq!(q * (-v) * q.inverse(), -v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                }
            }
        }
    }

    let axes = [
        Vector3::new(-11_f64,  14_f64,  2_f64 ), Vector3::new(-12_f64,  20_f64,  12_f64), Vector3::new(-3_f64,   0_f64,  -4_f64 ),
        Vector3::new( 5_f64,  -10_f64, -9_f64 ), Vector3::new(-5_f64,  -12_f64, -9_f64 ), Vector3::new(-17_f64,  12_f64, -14_f64),
        Vector3::new( 7_f64,  -16_f64, -18_f64), Vector3::new(-6_f64,  -6_f64,   11_f64), Vector3::new(-9_f64,   15_f64, -11_f64),
        Vector3::new(17_f64,  -14_f64, -13_f64), Vector3::new(-9_f64,   6_f64,   18_f64), Vector3::new( 6_f64,   2_f64,   0_f64 ),
        Vector3::new( 1_f64,   1_f64,   11_f64), Vector3::new( 1_f64,   4_f64,   6_f64 ), Vector3::new( 1_f64,  -3_f64,   12_f64),
        Vector3::new(13_f64,  -5_f64,   0_f64 ), Vector3::new(-3_f64,   13_f64,  2_f64 ), Vector3::new( 5_f64,   20_f64, -8_f64 ),
        Vector3::new(10_f64,   11_f64,  15_f64), Vector3::new( 11_f64,  0_f64,  -4_f64 ), Vector3::new( 19_f64, -10_f64,  5_f64 ),
    ].map(Unit::from_value);
    let angles = [
        Radians(f64::consts::PI / 16_f64),        Radians(f64::consts::PI / 12_f64),        Radians(f64::consts::PI / 8_f64),
        Radians(f64::consts::PI / 6_f64),         Radians(f64::consts::PI / 4_f64),         Radians(f64::consts::PI / 2_f64),
        Radians(f64::consts::PI),                 Radians(2_f64 * f64::consts::PI),         Radians(2_f64 * f64::consts::PI),
        Radians(4_f64 * f64::consts::PI),         Radians(5_f64 * f64::consts::PI),         Radians(6_f64 * f64::consts::PI),
        Radians(2_f64 * f64::consts::PI / 3_f64), Radians(2_f64 * f64::consts::PI / 5_f64), Radians(2_f64 * f64::consts::PI / 7_f64),
        Radians(3_f64 * f64::consts::PI / 3_f64), Radians(3_f64 * f64::consts::PI / 5_f64), Radians(3_f64 * f64::consts::PI / 7_f64),
        Radians(4_f64 * f64::consts::PI / 3_f64), Radians(4_f64 * f64::consts::PI / 5_f64), Radians(4_f64 * f64::consts::PI / 7_f64),
        Radians(5_f64 * f64::consts::PI / 3_f64), Radians(5_f64 * f64::consts::PI / 5_f64), Radians(5_f64 * f64::consts::PI / 7_f64),
        Radians(6_f64 * f64::consts::PI / 3_f64), Radians(6_f64 * f64::consts::PI / 5_f64), Radians(6_f64 * f64::consts::PI / 7_f64),
    ];
    let lengths1 = [1_f64, 2_f64, 3_f64, 4_f64, 5_f64, 6_f64, 7_f64, 8_f64, 9_f64, 10_f64, 11_f64];
    let lengths2 = [
        1_f64 / 2_f64, 1_f64 / 3_f64, 1_f64 / 4_f64, 1_f64 / 5_f64,  1_f64 / 6_f64,
        1_f64 / 7_f64, 1_f64 / 8_f64, 1_f64 / 9_f64, 1_f64 / 10_f64, 1_f64 / 11_f64,
    ];

    check_apply(&axes, &angles, &lengths1);
    check_apply(&axes, &angles, &lengths2);
}

#[rustfmt::skip]
#[test]
fn test_from_polar_decomposition_preserves_axis1() {
    fn check_apply(axes: &[Unit<Vector3<f64>>], angles: &[Radians<f64>], scales: &[f64], lengths: &[f64]) {
        for axis in axes.iter() {
            for angle in angles.iter().copied() {
                for scale in scales.iter().copied() {
                    for length in lengths.iter().copied() {
                        let q = Quaternion::from_polar_decomposition(scale, angle, axis);
                        let v = Quaternion::from_pure(axis.into_inner() * length);

                        assert_relative_eq!(q *   v  * q.inverse(),  v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                        assert_relative_eq!(q * (-v) * q.inverse(), -v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                    }
                }
            }
        }
    }

    let unit_x: Vector3<f64> = Vector3::unit_x();
    let unit_y: Vector3<f64> = Vector3::unit_y();
    let unit_z: Vector3<f64> = Vector3::unit_z();

    let axes1 = [unit_x, unit_y, unit_z, -unit_x, -unit_y, -unit_z].map(Unit::from_value);
    let axes2 = [
         unit_x +  unit_y,  unit_x +  unit_z,  unit_y +  unit_z,
         unit_x + -unit_y,  unit_x + -unit_z,  unit_y + -unit_z,
        -unit_x +  unit_y, -unit_x +  unit_z, -unit_y +  unit_z,
        -unit_x + -unit_y, -unit_x + -unit_z, -unit_y + -unit_z,
    ].map(Unit::from_value);
    let axes3 = [
         unit_x +  unit_y +  unit_z,  unit_x +  unit_y + -unit_z,  unit_x + -unit_y +  unit_z,
         unit_x + -unit_y + -unit_z, -unit_x +  unit_y +  unit_z, -unit_x +  unit_y + -unit_z,
        -unit_x + -unit_y +  unit_z, -unit_x + -unit_y + -unit_z,
    ].map(Unit::from_value);
    let angles = [
        Radians(f64::consts::PI / 16_f64),        Radians(f64::consts::PI / 12_f64),        Radians(f64::consts::PI / 8_f64),
        Radians(f64::consts::PI / 6_f64),         Radians(f64::consts::PI / 4_f64),         Radians(f64::consts::PI / 2_f64),
        Radians(f64::consts::PI),                 Radians(2_f64 * f64::consts::PI),         Radians(2_f64 * f64::consts::PI),
        Radians(4_f64 * f64::consts::PI),         Radians(5_f64 * f64::consts::PI),         Radians(6_f64 * f64::consts::PI),
        Radians(2_f64 * f64::consts::PI / 3_f64), Radians(2_f64 * f64::consts::PI / 5_f64), Radians(2_f64 * f64::consts::PI / 7_f64),
        Radians(3_f64 * f64::consts::PI / 3_f64), Radians(3_f64 * f64::consts::PI / 5_f64), Radians(3_f64 * f64::consts::PI / 7_f64),
        Radians(4_f64 * f64::consts::PI / 3_f64), Radians(4_f64 * f64::consts::PI / 5_f64), Radians(4_f64 * f64::consts::PI / 7_f64),
        Radians(5_f64 * f64::consts::PI / 3_f64), Radians(5_f64 * f64::consts::PI / 5_f64), Radians(5_f64 * f64::consts::PI / 7_f64),
        Radians(6_f64 * f64::consts::PI / 3_f64), Radians(6_f64 * f64::consts::PI / 5_f64), Radians(6_f64 * f64::consts::PI / 7_f64),
    ];
    let scales1 = [2_f64, 3_f64, 5_f64, 7_f64, 11_f64, 13_f64, 17_f64, 19_f64, 23_f64, 29_f64];
    let scales2 = [
        1_f64 / 2_f64,  1_f64 / 3_f64,  1_f64 / 5_f64,  1_f64 / 7_f64,  1_f64 / 11_f64,
        1_f64 / 13_f64, 1_f64 / 17_f64, 1_f64 / 19_f64, 1_f64 / 23_f64, 1_f64 / 29_f64,
    ];
    let lengths1 = [1_f64, 2_f64, 3_f64, 4_f64, 5_f64, 6_f64, 7_f64, 8_f64, 9_f64, 10_f64, 11_f64];
    let lengths2 = [
        1_f64 / 2_f64, 1_f64 / 3_f64, 1_f64 / 4_f64, 1_f64 / 5_f64,  1_f64 / 6_f64,
        1_f64 / 7_f64, 1_f64 / 8_f64, 1_f64 / 9_f64, 1_f64 / 10_f64, 1_f64 / 11_f64,
    ];

    check_apply(&axes1, &angles, &scales1, &lengths1);
    check_apply(&axes1, &angles, &scales1, &lengths2);
    check_apply(&axes1, &angles, &scales2, &lengths1);
    check_apply(&axes1, &angles, &scales2, &lengths2);
    check_apply(&axes2, &angles, &scales1, &lengths1);
    check_apply(&axes2, &angles, &scales1, &lengths2);
    check_apply(&axes2, &angles, &scales2, &lengths1);
    check_apply(&axes2, &angles, &scales2, &lengths2);
    check_apply(&axes3, &angles, &scales1, &lengths1);
    check_apply(&axes3, &angles, &scales1, &lengths2);
    check_apply(&axes3, &angles, &scales2, &lengths1);
    check_apply(&axes3, &angles, &scales2, &lengths2);
}


#[rustfmt::skip]
#[test]
fn test_from_polar_decomposition_preserves_axis2() {
    fn check_apply(axes: &[Unit<Vector3<f64>>], angles: &[Radians<f64>], scales: &[f64], lengths: &[f64]) {
        for axis in axes.iter() {
            for angle in angles.iter().copied() {
                for scale in scales.iter().copied() {
                    for length in lengths.iter().copied() {
                        let q = Quaternion::from_polar_decomposition(scale, angle, axis);
                        let v = Quaternion::from_pure(axis.into_inner() * length);

                        assert_relative_eq!(q *   v  * q.inverse(),  v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                        assert_relative_eq!(q * (-v) * q.inverse(), -v, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                    }
                }
            }
        }
    }

    let axes = [
        Vector3::new(-11_f64,  14_f64,  2_f64 ), Vector3::new(-12_f64,  20_f64,  12_f64), Vector3::new(-3_f64,   0_f64,  -4_f64 ),
        Vector3::new( 5_f64,  -10_f64, -9_f64 ), Vector3::new(-5_f64,  -12_f64, -9_f64 ), Vector3::new(-17_f64,  12_f64, -14_f64),
        Vector3::new( 7_f64,  -16_f64, -18_f64), Vector3::new(-6_f64,  -6_f64,   11_f64), Vector3::new(-9_f64,   15_f64, -11_f64),
        Vector3::new(17_f64,  -14_f64, -13_f64), Vector3::new(-9_f64,   6_f64,   18_f64), Vector3::new( 6_f64,   2_f64,   0_f64 ),
        Vector3::new( 1_f64,   1_f64,   11_f64), Vector3::new( 1_f64,   4_f64,   6_f64 ), Vector3::new( 1_f64,  -3_f64,   12_f64),
        Vector3::new(13_f64,  -5_f64,   0_f64 ), Vector3::new(-3_f64,   13_f64,  2_f64 ), Vector3::new( 5_f64,   20_f64, -8_f64 ),
        Vector3::new(10_f64,   11_f64,  15_f64), Vector3::new( 11_f64,  0_f64,  -4_f64 ), Vector3::new( 19_f64, -10_f64,  5_f64 ),
    ].map(Unit::from_value);
    let angles = [
        Radians(f64::consts::PI / 16_f64),        Radians(f64::consts::PI / 12_f64),        Radians(f64::consts::PI / 8_f64),
        Radians(f64::consts::PI / 6_f64),         Radians(f64::consts::PI / 4_f64),         Radians(f64::consts::PI / 2_f64),
        Radians(f64::consts::PI),                 Radians(2_f64 * f64::consts::PI),         Radians(2_f64 * f64::consts::PI),
        Radians(4_f64 * f64::consts::PI),         Radians(5_f64 * f64::consts::PI),         Radians(6_f64 * f64::consts::PI),
        Radians(2_f64 * f64::consts::PI / 3_f64), Radians(2_f64 * f64::consts::PI / 5_f64), Radians(2_f64 * f64::consts::PI / 7_f64),
        Radians(3_f64 * f64::consts::PI / 3_f64), Radians(3_f64 * f64::consts::PI / 5_f64), Radians(3_f64 * f64::consts::PI / 7_f64),
        Radians(4_f64 * f64::consts::PI / 3_f64), Radians(4_f64 * f64::consts::PI / 5_f64), Radians(4_f64 * f64::consts::PI / 7_f64),
        Radians(5_f64 * f64::consts::PI / 3_f64), Radians(5_f64 * f64::consts::PI / 5_f64), Radians(5_f64 * f64::consts::PI / 7_f64),
        Radians(6_f64 * f64::consts::PI / 3_f64), Radians(6_f64 * f64::consts::PI / 5_f64), Radians(6_f64 * f64::consts::PI / 7_f64),
    ];
    let scales1 = [2_f64, 3_f64, 5_f64, 7_f64, 11_f64, 13_f64, 17_f64, 19_f64, 23_f64, 29_f64];
    let scales2 = [
        1_f64 / 2_f64,  1_f64 / 3_f64,  1_f64 / 5_f64,  1_f64 / 7_f64,  1_f64 / 11_f64,
        1_f64 / 13_f64, 1_f64 / 17_f64, 1_f64 / 19_f64, 1_f64 / 23_f64, 1_f64 / 29_f64,
    ];
    let lengths1 = [1_f64, 2_f64, 3_f64, 4_f64, 5_f64, 6_f64, 7_f64, 8_f64, 9_f64, 10_f64, 11_f64];
    let lengths2 = [
        1_f64 / 2_f64, 1_f64 / 3_f64, 1_f64 / 4_f64, 1_f64 / 5_f64,  1_f64 / 6_f64,
        1_f64 / 7_f64, 1_f64 / 8_f64, 1_f64 / 9_f64, 1_f64 / 10_f64, 1_f64 / 11_f64,
    ];

    check_apply(&axes, &angles, &scales1, &lengths1);
    check_apply(&axes, &angles, &scales1, &lengths2);
    check_apply(&axes, &angles, &scales2, &lengths1);
    check_apply(&axes, &angles, &scales2, &lengths2);
}
