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
fn test_to_affine_matrix_mut_translation1() {
    let vector = Vector3::new(2_f64, 3_f64, 5_f64);
    let dual_quaternion = DualQuaternion::from_translation(&vector);
    let expected = Matrix4x4::new(
        1_f64,     0_f64,     0_f64,     0_f64,
        0_f64,     1_f64,     0_f64,     0_f64,
        0_f64,     0_f64,     1_f64,     0_f64,
        vector[0], vector[1], vector[2], 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation01() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         0_f64, 1_f64, 0_f64, 0_f64,
        -1_f64, 0_f64, 0_f64, 0_f64,
         0_f64, 0_f64, 1_f64, 0_f64,
         0_f64, 0_f64, 0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation02() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        0_f64, 0_f64, -1_f64, 0_f64,
        0_f64, 1_f64,  0_f64, 0_f64,
        1_f64, 0_f64,  0_f64, 0_f64,
        0_f64, 0_f64,  0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation03() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 1_f64, 0_f64,
        0_f64, -1_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation04() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        0_f64, -1_f64, 0_f64, 0_f64,
        1_f64,  0_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 1_f64, 0_f64,
        0_f64,  0_f64, 0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation05() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         0_f64, 0_f64, 1_f64, 0_f64,
         0_f64, 1_f64, 0_f64, 0_f64,
        -1_f64, 0_f64, 0_f64, 0_f64,
         0_f64, 0_f64, 0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation06() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,  0_f64, 0_f64,
        0_f64, 0_f64, -1_f64, 0_f64,
        0_f64, 1_f64,  0_f64, 0_f64,
        0_f64, 0_f64,  0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation07() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
         0_f64,                    0_f64,                    1_f64, 0_f64,
         0_f64,                    0_f64,                    0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation08() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                    1_f64,  0_f64,                    0_f64,
        1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                    0_f64,  0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation09() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64,                    0_f64,                    0_f64,
        0_f64,  1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,  0_f64,                    0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation10() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        0_f64,                     0_f64,                    1_f64, 0_f64,
        0_f64,                     0_f64,                    0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation11() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    1_f64, 0_f64,                    0_f64,
        -1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    0_f64, 0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation12() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,                     0_f64,                    0_f64,
        0_f64, 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, 0_f64,                     0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation13() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
          1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
         -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64, 0_f64,
          0_f64,                    0_f64,                    1_f64, 0_f64,
          0_f64,                    0_f64,                    0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation14() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64,                    1_f64,  0_f64,                    0_f64,
        f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64,            0_f64,
        0_f64,                    0_f64,  0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation15() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64,                    0_f64,                    0_f64,
        0_f64,  1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64,
        0_f64,  0_f64,                    0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation16() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
        f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64, 0_f64,
        0_f64,                     0_f64,                    1_f64, 0_f64,
        0_f64,                     0_f64,                    0_f64, 1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation17() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / 2_f64,            0_f64, f64::sqrt(3_f64) / 2_f64, 0_f64,
         0_f64,                    1_f64, 0_f64,                    0_f64,
        -f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64,            0_f64,
         0_f64,                    0_f64, 0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_rotation18() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,                     0_f64,                    0_f64,
        0_f64, 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64, f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64,
        0_f64, 0_f64,                     0_f64,                    1_f64,
    );
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw01() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw02() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw03() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw04() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw05() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw06() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw07() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw08() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw09() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw10() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw11() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw12() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw13() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw14() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw15() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw16() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw17() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_mut_screw18() {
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
    let mut result = Matrix4x4::zero();
    dual_quaternion.to_affine_matrix_mut(&mut result);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
