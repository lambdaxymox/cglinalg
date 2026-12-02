//! Shearing along the plane `(1 / 2) * x + 1 - y == 0`
//! with origin `[2, 2]`, direction `[2 / sqrt(5), 1 / sqrt(5)]`, and
//! normal `[-1 / sqrt(5), 2 / sqrt(5)]`.
use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix3x3,
    Point2,
    Unit,
    Vector2,
};
use cglinalg_transform::{
    Rotation2,
    Shear2,
    Translation2,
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

fn translation() -> Translation2<f64> {
    Translation2::from_vector(&Vector2::new(0_f64, 1_f64))
}

fn translation_inv() -> Translation2<f64> {
    Translation2::from_vector(&Vector2::new(0_f64, -1_f64))
}

fn rotation() -> Rotation2<f64> {
    let rotation_angle = rotation_angle();

    Rotation2::from_angle(rotation_angle)
}

fn rotation_inv() -> Rotation2<f64> {
    let rotation_angle = rotation_angle();

    Rotation2::from_angle(-rotation_angle)
}

#[rustfmt::skip]
fn rotation_matrix() -> Matrix3x3<f64> {
    Matrix3x3::new(
         2_f64 / f64::sqrt(5_f64), 1_f64 / f64::sqrt(5_f64), 0_f64,
        -1_f64 / f64::sqrt(5_f64), 2_f64 / f64::sqrt(5_f64), 0_f64,
         0_f64,                    0_f64,                    1_f64,
    )
}

#[rustfmt::skip]
fn rotation_matrix_inv() -> Matrix3x3<f64> {
    Matrix3x3::new(
        2_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64), 0_f64,
        1_f64 / f64::sqrt(5_f64),  2_f64 / f64::sqrt(5_f64), 0_f64,
        0_f64,                     0_f64,                    1_f64,
    )
}

#[rustfmt::skip]
fn shear_matrix_xy() -> Shear2<f64> {
    let shear_factor = shear_factor();

    Shear2::from_shear_xy(shear_factor)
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
    let rotation = rotation();
    let expected = rotation_matrix();
    let result = rotation.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_rotation_inv_matrix() {
    let rotation_inv = rotation_inv();
    let expected = rotation_matrix_inv();
    let result = rotation_inv.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn tests_from_affine_shear_coordinates() {
    let translation = translation();
    let rotation = rotation();
    let vertices = [
        Point2::new( 1_f64 / f64::sqrt(5_f64),  3_f64 / f64::sqrt(5_f64) + 1_f64),
        Point2::new(-3_f64 / f64::sqrt(5_f64),  1_f64 / f64::sqrt(5_f64) + 1_f64),
        Point2::new(-1_f64 / f64::sqrt(5_f64), -3_f64 / f64::sqrt(5_f64) + 1_f64),
        Point2::new( 3_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64) + 1_f64),
    ];
    let rotated_vertices = [
        Point2::new( 1_f64,  1_f64),
        Point2::new(-1_f64,  1_f64),
        Point2::new(-1_f64, -1_f64),
        Point2::new( 1_f64, -1_f64),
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
    let rotated_origin = Point2::new(f64::sqrt(5_f64), 0_f64);
    let result_rotated_translated_origin = translation * rotation * rotated_origin;

    assert_relative_eq!(
        result_rotated_translated_origin,
        origin,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_from_affine_shear_direction() {
    let direction = direction();
    let translation_inv = translation_inv();
    let rotation_inv = rotation_inv();
    let expected = Vector2::unit_x();
    let result = {
        let _direction = direction.into_inner();
        translation_inv * rotation_inv * _direction
    };

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_normal() {
    let normal = normal();
    let translation_inv = translation_inv();
    let rotation_inv = rotation_inv();
    let expected = Vector2::unit_y();
    let result = {
        let _normal = normal.into_inner();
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
    let shear = Shear2::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector2::new( 1_f64 / f64::sqrt(5_f64),  3_f64 / f64::sqrt(5_f64) + 1_f64),
        Vector2::new(-3_f64 / f64::sqrt(5_f64),  1_f64 / f64::sqrt(5_f64) + 1_f64),
        Vector2::new(-1_f64 / f64::sqrt(5_f64), -3_f64 / f64::sqrt(5_f64) + 1_f64),
        Vector2::new( 3_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64) + 1_f64),
    ];
    let expected = [
        Vector2::new(
             (1_f64 / f64::sqrt(5_f64)) + (2_f64 / f64::sqrt(5_f64)) * shear_factor,
             (3_f64 / f64::sqrt(5_f64)) + (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
        ),
        Vector2::new(
            -(3_f64 / f64::sqrt(5_f64)) + (2_f64 / f64::sqrt(5_f64)) * shear_factor,
             (1_f64 / f64::sqrt(5_f64))  + (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
        ),
        Vector2::new(
            -(1_f64 / f64::sqrt(5_f64)) - (2_f64 / f64::sqrt(5_f64)) * shear_factor,
            -(3_f64 / f64::sqrt(5_f64)) - (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
        ),
        Vector2::new(
             (3_f64 / f64::sqrt(5_f64)) - (2_f64 / f64::sqrt(5_f64)) * shear_factor,
            -(1_f64 / f64::sqrt(5_f64)) - (1_f64 / f64::sqrt(5_f64)) * shear_factor + 1_f64,
        ),
    ];
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_matrix() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let shear = Shear2::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let expected = Matrix3x3::new(
         1_f64 - (2_f64 / 5_f64) * shear_factor, -(1_f64 / 5_f64) * shear_factor,         0_f64,
         (4_f64 / 5_f64) * shear_factor,          1_f64 + (2_f64 / 5_f64) * shear_factor, 0_f64,
        -(4_f64 / 5_f64) * shear_factor,         -(2_f64 / 5_f64) * shear_factor,         1_f64
    );
    let result = shear.to_affine_matrix();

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
    let shear = Shear2::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let expected = shear.to_transform();
    let result = {
        let isometry = (translation * rotation).to_transform();
        let isometry_inv = (rotation_inv * translation_inv).to_transform();
        let _shear_matrix_xy = shear_matrix_xy.to_transform();
        isometry * _shear_matrix_xy * isometry_inv
    };

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_shearing_plane() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let shear = Shear2::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector2::new( 1_f64 / f64::sqrt(5_f64),  1_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64),
        Vector2::new(-3_f64 / f64::sqrt(5_f64), -3_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64),
        Vector2::new(-1_f64 / f64::sqrt(5_f64), -1_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64),
        Vector2::new( 3_f64 / f64::sqrt(5_f64),  3_f64 / (2_f64 * f64::sqrt(5_f64)) + 1_f64),
        Vector2::new( 0_f64, 1_f64),

    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
