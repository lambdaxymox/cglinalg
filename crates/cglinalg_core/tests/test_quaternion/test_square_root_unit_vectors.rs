use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
fn angles1() -> ([Radians<f64>; 25], [Radians<f64>; 25]) {
    let pi = f64::consts::PI;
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
    let half_angles = [
        Radians(0_f64),
        Radians(pi / 32_f64),          Radians(3_f64 * pi / 32_f64),  Radians(5_f64 * pi / 32_f64),
        Radians(7_f64 * pi / 32_f64),  Radians(9_f64 * pi / 32_f64),  Radians(11_f64 * pi / 32_f64),
        Radians(13_f64 * pi / 32_f64), Radians(15_f64 * pi / 32_f64),
        Radians(pi / 24_f64),          Radians(5_f64 * pi / 24_f64),  Radians(7_f64 * pi / 24_f64),
        Radians(11_f64 * pi / 24_f64),
        Radians(pi / 16_f64),          Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 16_f64),
        Radians(pi / 12_f64),          Radians(5_f64 * pi / 12_f64),
        Radians(pi / 8_f64),           Radians(3_f64 * pi / 8_f64),
        Radians(pi / 6_f64),           Radians(2_f64 * pi / 6_f64),
        Radians(pi / 4_f64),
        Radians(pi / 2_f64),
    ];

    (angles, half_angles)
}

#[rustfmt::skip]
fn angles2() -> ([Radians<f64>; 24], [Radians<f64>; 24]) {
    let pi = f64::consts::PI;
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
        // Radians(2_f64 * pi),
    ];
    let half_angles = [
        Radians(0_f64),
        Radians(17_f64 * pi / 32_f64), Radians(19_f64 * pi / 32_f64), Radians(21_f64 * pi / 32_f64),
        Radians(23_f64 * pi / 32_f64), Radians(25_f64 * pi / 32_f64), Radians(27_f64 * pi / 32_f64),
        Radians(29_f64 * pi / 32_f64), Radians(31_f64 * pi / 32_f64),
        Radians(13_f64 * pi / 24_f64), Radians(17_f64 * pi / 24_f64), Radians(19_f64 * pi / 24_f64),
        Radians(23_f64 * pi / 24_f64),
        Radians(9_f64 * pi / 16_f64),  Radians(11_f64 * pi / 16_f64), Radians(13_f64 * pi / 16_f64),
        Radians(15_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 12_f64),  Radians(11_f64 * pi / 12_f64),
        Radians(5_f64 * pi / 8_f64),   Radians(7_f64 * pi / 8_f64),
        Radians(4_f64 * pi / 6_f64),   Radians(5_f64 * pi / 6_f64),
        Radians(3_f64 * pi / 4_f64),
        // Radians(2_f64 * pi / 2_f64),
    ];

    (angles, half_angles)
}

#[rustfmt::skip]
fn axes1() -> [Unit<Vector3<f64>>; 6] {
    [
        Unit::from_value( Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value( Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value( Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ]
}

#[rustfmt::skip]
fn axes2() -> [Unit<Vector3<f64>>; 12] {
    [
        Unit::from_value(Vector3::new( 1_f64,  1_f64, 0_f64)),
        Unit::from_value(Vector3::new( 1_f64, -1_f64, 0_f64)),
        Unit::from_value(Vector3::new(-1_f64,  1_f64, 0_f64)),
        Unit::from_value(Vector3::new(-1_f64, -1_f64, 0_f64)),

        Unit::from_value(Vector3::new( 1_f64, 0_f64,  1_f64)),
        Unit::from_value(Vector3::new( 1_f64, 0_f64, -1_f64)),
        Unit::from_value(Vector3::new(-1_f64, 0_f64,  1_f64)),
        Unit::from_value(Vector3::new(-1_f64, 0_f64, -1_f64)),

        Unit::from_value(Vector3::new(0_f64,  1_f64,  1_f64)),
        Unit::from_value(Vector3::new(0_f64,  1_f64, -1_f64)),
        Unit::from_value(Vector3::new(0_f64, -1_f64,  1_f64)),
        Unit::from_value(Vector3::new(0_f64, -1_f64, -1_f64)),
    ]
}

#[rustfmt::skip]
fn axes3() -> [Unit<Vector3<f64>>; 8] {
    [
        Unit::from_value(Vector3::new( 1_f64,  1_f64,  1_f64)),
        Unit::from_value(Vector3::new( 1_f64,  1_f64, -1_f64)),
        Unit::from_value(Vector3::new( 1_f64, -1_f64,  1_f64)),
        Unit::from_value(Vector3::new( 1_f64, -1_f64, -1_f64)),
        Unit::from_value(Vector3::new(-1_f64,  1_f64,  1_f64)),
        Unit::from_value(Vector3::new(-1_f64,  1_f64, -1_f64)),
        Unit::from_value(Vector3::new(-1_f64, -1_f64,  1_f64)),
        Unit::from_value(Vector3::new(-1_f64, -1_f64, -1_f64)),
    ]
}

#[test]
fn test_quaternion_sqrt_unit_vectors1_1() {
    let (angles, half_angles) = angles1();
    let axes = axes1();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = Quaternion::from_axis_angle(axis, half_angles[i]);
            let result = quaternion.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_sqrt_unit_vectors1_2() {
    let (angles, half_angles) = angles1();
    let axes = axes2();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = Quaternion::from_axis_angle(axis, half_angles[i]);
            let result = quaternion.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_sqrt_unit_vectors1_3() {
    let (angles, half_angles) = angles1();
    let axes = axes3();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = Quaternion::from_axis_angle(axis, half_angles[i]);
            let result = quaternion.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_sqrt_unit_vectors2_1() {
    let (angles, half_angles) = angles2();
    let axes = axes1();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = half_angles[i].0;
            let result = quaternion.arg();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_sqrt_unit_vectors2_2() {
    let (angles, half_angles) = angles2();
    let axes = axes2();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = Quaternion::from_axis_angle(axis, half_angles[i]);
            let result = quaternion.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_sqrt_unit_vectors2_3() {
    let (angles, half_angles) = angles2();
    let axes = axes3();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = Quaternion::from_axis_angle(axis, half_angles[i]);
            let result = quaternion.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}
