//! Shearing along the plane `(1 / 2) * x + 1 - y == 0`
//! with origin `[2, 2]`, direction `[2 / sqrt(5), 1 / sqrt(5)]`, and
//! normal `[-1 / sqrt(5), 2 / sqrt(5)]`.
use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix3x3,
    Point2,
    Unit,
    Vector2,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

fn shear_factor() -> f64 {
    7_f64
}

fn rotation_angle() -> Radians<f64> {
    Radians(f64::atan2(1_f64, 2_f64))
}

fn origin() -> Point2<f64> {
    Point2::new(2_f64, 2_f64)
}

fn direction() -> Unit<Vector2<f64>> {
    Unit::from_value(Vector2::new(2_f64 / f64::sqrt(5_f64), 1_f64 / f64::sqrt(5_f64)))
}

fn normal() -> Unit<Vector2<f64>> {
    Unit::from_value(Vector2::new(-1_f64 / f64::sqrt(5_f64), 2_f64 / f64::sqrt(5_f64)))
}

fn translation() -> Matrix3x3<f64> {
    Matrix3x3::from_affine_translation(&Vector2::new(0_f64, 1_f64))
}

fn translation_inv() -> Matrix3x3<f64> {
    Matrix3x3::from_affine_translation(&Vector2::new(0_f64, -1_f64))
}

#[rustfmt::skip]
fn rotation() -> Matrix3x3<f64> {
    Matrix3x3::new(
         2_f64 / f64::sqrt(5_f64), 1_f64 / f64::sqrt(5_f64), 0_f64,
        -1_f64 / f64::sqrt(5_f64), 2_f64 / f64::sqrt(5_f64), 0_f64,
         0_f64,                    0_f64,                    1_f64,
    )
}

#[rustfmt::skip]
fn rotation_inv() -> Matrix3x3<f64> {
    Matrix3x3::new(
        2_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64), 0_f64,
        1_f64 / f64::sqrt(5_f64),  2_f64 / f64::sqrt(5_f64), 0_f64,
        0_f64,                     0_f64,                    1_f64,
    )
}

#[rustfmt::skip]
fn shear_matrix_xy() -> Matrix3x3<f64> {
    let shear_factor = shear_factor();

    Matrix3x3::new(
        1_f64,        0_f64, 0_f64,
        shear_factor, 1_f64, 0_f64,
        0_f64,        0_f64, 1_f64
    )
}

#[test]
fn test_from_affine_shear_rotation_angle() {
    let rotation_angle = rotation_angle();

    assert_relative_eq!(
        rotation_angle.cos(),
        2_f64 / f64::sqrt(5_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
    assert_relative_eq!(
        rotation_angle.sin(),
        1_f64 / f64::sqrt(5_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_from_affine_rotation_matrix() {
    let rotation_angle = rotation_angle();
    let expected = rotation();
    let result = Matrix3x3::from_affine_angle(rotation_angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn tests_from_affine_shear_coordinates() {
    let translation = translation();
    let rotation = rotation();
    let vertices = [
        Vector3::new( 1_f64 / f64::sqrt(5_f64),  3_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
        Vector3::new(-3_f64 / f64::sqrt(5_f64),  1_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
        Vector3::new(-1_f64 / f64::sqrt(5_f64), -3_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
        Vector3::new( 3_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
    ];
    let rotated_vertices = [
        Vector3::new( 1_f64,  1_f64, 1_f64),
        Vector3::new(-1_f64,  1_f64, 1_f64),
        Vector3::new(-1_f64, -1_f64, 1_f64),
        Vector3::new( 1_f64, -1_f64, 1_f64),
    ];
    let expected = vertices;
    let result = rotated_vertices.map(|v| translation * rotation * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_origin() {
    let origin = origin();
    let translation = translation();
    let rotation = rotation();
    let rotated_origin = Vector3::new(f64::sqrt(5_f64), 0_f64, 1_f64);
    let result_rotated_translated_origin = translation * rotation * rotated_origin;

    assert_relative_eq!(
        result_rotated_translated_origin[0],
        origin[0],
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
    assert_relative_eq!(
        result_rotated_translated_origin[1],
        origin[1],
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
    assert_relative_eq!(
        result_rotated_translated_origin[2],
        1_f64,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_from_affine_shear_direction() {
    let direction = direction();
    let translation_inv = translation_inv();
    let rotation_inv = rotation_inv();
    let expected = Vector2::unit_x().extend(0_f64);
    let result = {
        let _direction = direction.into_inner().extend(0_f64);
        translation_inv * rotation_inv * _direction
    };

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_normal() {
    let normal = normal();
    let translation_inv = translation_inv();
    let rotation_inv = rotation_inv();
    let expected = Vector2::unit_y().extend(0_f64);
    let result = {
        let _normal = normal.into_inner().extend(0_f64);
        translation_inv * rotation_inv * _normal
    };

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_vertices() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64 / f64::sqrt(5_f64),  3_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
        Vector3::new(-3_f64 / f64::sqrt(5_f64),  1_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
        Vector3::new(-1_f64 / f64::sqrt(5_f64), -3_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
        Vector3::new( 3_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64) + 1_f64, 1_f64),
    ];
    let expected = [
        Vector3::new(
            (1_f64 / f64::sqrt(5_f64)) + (2_f64 / f64::sqrt(5_f64)) * shear_factor,
            (3_f64 / f64::sqrt(5_f64)) + (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
            1_f64,
        ),
        Vector3::new(
            -(3_f64 / f64::sqrt(5_f64)) + (2_f64 / f64::sqrt(5_f64)) * shear_factor,
             (1_f64 / f64::sqrt(5_f64))  + (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
             1_f64,
        ),
        Vector3::new(
            -(1_f64 / f64::sqrt(5_f64)) - (2_f64 / f64::sqrt(5_f64)) * shear_factor,
            -(3_f64 / f64::sqrt(5_f64)) - (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
             1_f64,
        ),
        Vector3::new(
             (3_f64 / f64::sqrt(5_f64)) - (2_f64 / f64::sqrt(5_f64)) * shear_factor,
            -(1_f64 / f64::sqrt(5_f64)) - (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
             1_f64,
        ),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_matrix() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let expected = Matrix3x3::new(
         1_f64 - (2_f64 / 5_f64) * shear_factor, -(1_f64 / 5_f64) * shear_factor,         0_f64,
         (4_f64 / 5_f64) * shear_factor,          1_f64 + (2_f64 / 5_f64) * shear_factor, 0_f64,
        -(4_f64 / 5_f64) * shear_factor,         -(2_f64 / 5_f64) * shear_factor,         1_f64,
    );
    let result = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_matrix_alternative_path() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let translation = translation();
    let translation_inv = translation_inv();
    let rotation = rotation();
    let rotation_inv = rotation_inv();
    let shear_matrix_xy = shear_matrix_xy();
    let expected = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let result = (translation * rotation) * shear_matrix_xy * (rotation_inv * translation_inv);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_shearing_plane() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64 / f64::sqrt(5_f64),  1_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64, 1_f64),
        Vector3::new(-3_f64 / f64::sqrt(5_f64), -3_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64, 1_f64),
        Vector3::new(-1_f64 / f64::sqrt(5_f64), -1_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64, 1_f64),
        Vector3::new( 3_f64 / f64::sqrt(5_f64),  3_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64, 1_f64),
        Vector3::new( 0_f64, 1_f64, 1_f64),

    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
