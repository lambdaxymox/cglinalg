use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    DualQuaternion,
    Matrix4x4,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_translation1() {
    let vector = Vector3::new(2_f64, 3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_translation(&vector);
    let expected = Matrix4x4::new(
        1_f64,     0_f64,     0_f64,     0_f64,
        0_f64,     1_f64,     0_f64,     0_f64,
        0_f64,     0_f64,     1_f64,     0_f64,
        vector[0], vector[1], vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation01() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         0_f64, 1_f64, 0_f64, 0_f64,
        -1_f64, 0_f64, 0_f64, 0_f64,
         0_f64, 0_f64, 1_f64, 0_f64,
         0_f64, 0_f64, 0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation02() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        0_f64, 0_f64, -1_f64, 0_f64,
        0_f64, 1_f64,  0_f64, 0_f64,
        1_f64, 0_f64,  0_f64, 0_f64,
        0_f64, 0_f64,  0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation03() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 1_f64, 0_f64,
        0_f64, -1_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation04() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        0_f64, -1_f64, 0_f64, 0_f64,
        1_f64,  0_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 1_f64, 0_f64,
        0_f64,  0_f64, 0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation05() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         0_f64, 0_f64, 1_f64, 0_f64,
         0_f64, 1_f64, 0_f64, 0_f64,
        -1_f64, 0_f64, 0_f64, 0_f64,
         0_f64, 0_f64, 0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation06() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,  0_f64, 0_f64,
        0_f64, 0_f64, -1_f64, 0_f64,
        0_f64, 1_f64,  0_f64, 0_f64,
        0_f64, 0_f64,  0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation07() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
         0_f64,                    0_f64,                    1_f64, 0_f64,
         0_f64,                    0_f64,                    0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation08() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                    1_f64,  0_f64,                    0_f64,
        1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                    0_f64,  0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation09() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64,                    0_f64,                    0_f64,
        0_f64,  1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,  0_f64,                    0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation10() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        0_f64,                     0_f64,                    1_f64, 0_f64,
        0_f64,                     0_f64,                    0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation11() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    1_f64, 0_f64,                    0_f64,
        -1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    0_f64, 0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation12() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,                     0_f64,                    0_f64,
        0_f64, 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, 0_f64,                     0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation13() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
          1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
         -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64, 0_f64,
          0_f64,                    0_f64,                    1_f64, 0_f64,
          0_f64,                    0_f64,                    0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation14() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64,                    1_f64,  0_f64,                    0_f64,
        f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64,            0_f64,
        0_f64,                    0_f64,  0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation15() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64,                    0_f64,                    0_f64,
        0_f64,  1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64,
        0_f64,  0_f64,                    0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation16() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
        f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64, 0_f64,
        0_f64,                     0_f64,                    1_f64, 0_f64,
        0_f64,                     0_f64,                    0_f64, 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation17() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / 2_f64,            0_f64, f64::sqrt(3_f64) / 2_f64, 0_f64,
         0_f64,                    1_f64, 0_f64,                    0_f64,
        -f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64,            0_f64,
         0_f64,                    0_f64, 0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation18() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,                     0_f64,                    0_f64,
        0_f64, 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64, f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64,
        0_f64, 0_f64,                     0_f64,                    1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw01() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
         0_f64,     1_f64,     0_f64,     0_f64,
        -1_f64,     0_f64,     0_f64,     0_f64,
         0_f64,     0_f64,     1_f64,     0_f64,
         vector[0], vector[1], vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw02() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        0_f64,     0_f64,     -1_f64,     0_f64,
        0_f64,     1_f64,      0_f64,     0_f64,
        1_f64,     0_f64,      0_f64,     0_f64,
        vector[0], vector[1],  vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw03() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64,      0_f64,     0_f64,     0_f64,
        0_f64,      0_f64,     1_f64,     0_f64,
        0_f64,     -1_f64,     0_f64,     0_f64,
        vector[0],  vector[1], vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw04() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        0_f64,     -1_f64,      0_f64,     0_f64,
        1_f64,      0_f64,      0_f64,     0_f64,
        0_f64,      0_f64,      1_f64,     0_f64,
        vector[0],  vector[1],  vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw05() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
         0_f64,     0_f64,      1_f64,     0_f64,
         0_f64,     1_f64,      0_f64,     0_f64,
        -1_f64,     0_f64,      0_f64,     0_f64,
         vector[0], vector[1],  vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw06() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64,     0_f64,      0_f64,     0_f64,
        0_f64,     0_f64,     -1_f64,     0_f64,
        0_f64,     1_f64,      0_f64,     0_f64,
        vector[0], vector[1],  vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw07() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,     0_f64,
        -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,     0_f64,
         0_f64,                    0_f64,                    1_f64,     0_f64,
         vector[0],                vector[1],                vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw08() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), 0_f64,     -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                    1_f64,      0_f64,                    0_f64,
        1_f64 / f64::sqrt(2_f64), 0_f64,      1_f64 / f64::sqrt(2_f64), 0_f64,
        vector[0],                vector[1],  vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw09() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64,      0_f64,                    0_f64,                    0_f64,
        0_f64,      1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,     -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        vector[0],  vector[1],                vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw10() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64,     0_f64,
        1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64,     0_f64,
        0_f64,                     0_f64,                    1_f64,     0_f64,
        vector[0],                 vector[1],                vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw11() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 0_f64,     1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    1_f64,     0_f64,                    0_f64,
        -1_f64 / f64::sqrt(2_f64), 0_f64,     1_f64 / f64::sqrt(2_f64), 0_f64,
         vector[0],                vector[1], vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw12() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64,     0_f64,                     0_f64,                    0_f64,
        0_f64,     1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,     1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64,
        vector[0], vector[1],                 vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw13() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64,     0_f64,
        -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64,     0_f64,
        0_f64,                     0_f64,                    1_f64,     0_f64,
        vector[0],                 vector[1],                vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw14() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            0_f64,     -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64,                    1_f64,      0_f64,                    0_f64,
        f64::sqrt(3_f64) / 2_f64, 0_f64,      1_f64 / 2_f64,            0_f64,
        vector[0],                vector[1],  vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw15() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64,      0_f64,                    0_f64,                    0_f64,
        0_f64,      1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64,     -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64,
        vector[0],  vector[1],                vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw16() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64,     0_f64,
        f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64,     0_f64,
        0_f64,                     0_f64,                    1_f64,     0_f64,
        vector[0],                 vector[1],                vector[2], 1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw17() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
         1_f64 / 2_f64,            0_f64,     f64::sqrt(3_f64) / 2_f64, 0_f64,
         0_f64,                    1_f64,     0_f64,                    0_f64,
        -f64::sqrt(3_f64) / 2_f64, 0_f64,     1_f64 / 2_f64,            0_f64,
         vector[0],                vector[1], vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_screw18() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let vector = Vector3::new(2_f64, -3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    let expected = Matrix4x4::new(
        1_f64,     0_f64,                     0_f64,                    0_f64,
        0_f64,     1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64,     f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64,
        vector[0], vector[1],                 vector[2],                1_f64,
    );
    let result = dual_quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
