//! Shearing about the line `y == (1 / 2) * x`.
use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix2x2,
    Unit,
    Vector2,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

fn shear_factor() -> f64 {
    5_f64
}

fn rotation_angle() -> Radians<f64> {
    Radians(f64::atan2(1_f64, 2_f64))
}

fn direction() -> Unit<Vector2<f64>> {
    Unit::from_value(Vector2::new(2_f64, 1_f64))
}

fn normal() -> Unit<Vector2<f64>> {
    Unit::from_value(Vector2::new(-1_f64, 2_f64))
}

#[rustfmt::skip]
fn rotation() -> Matrix2x2<f64> {
    Matrix2x2::new(
         2_f64 / f64::sqrt(5_f64),
         1_f64 / f64::sqrt(5_f64),
        -1_f64 / f64::sqrt(5_f64),
         2_f64 / f64::sqrt(5_f64),
    )
}

#[rustfmt::skip]
fn rotation_inv() -> Matrix2x2<f64> {
    Matrix2x2::new(
         2_f64 / f64::sqrt(5_f64),
        -1_f64 / f64::sqrt(5_f64),
         1_f64 / f64::sqrt(5_f64),
         2_f64 / f64::sqrt(5_f64),
    )
}

fn shear_matrix_xy() -> Matrix2x2<f64> {
    let shear_factor = shear_factor();

    Matrix2x2::new(1_f64, 0_f64, shear_factor, 1_f64)
}

#[test]
fn test_from_shear_rotation_angle() {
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
fn test_from_shear_rotation_matrix() {
    let rotation_angle = rotation_angle();
    let expected = rotation();
    let result = Matrix2x2::from_angle(rotation_angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_rotation_matrix_inv() {
    let rotation_angle = rotation_angle();
    let computed_rotation = Matrix2x2::from_angle(rotation_angle);
    let expected = rotation_inv();
    let result = computed_rotation.try_inverse().unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_vertices_xy() {
    let vertices = [
        Vector2::new( 1_f64 / f64::sqrt(5_f64),  3_f64 / f64::sqrt(5_f64)),
        Vector2::new(-3_f64 / f64::sqrt(5_f64),  1_f64 / f64::sqrt(5_f64)),
        Vector2::new(-1_f64 / f64::sqrt(5_f64), -3_f64 / f64::sqrt(5_f64)),
        Vector2::new( 3_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64)),
    ];
    let rotation = rotation();
    let vertices_xy = [
        Vector2::new( 1_f64,  1_f64),
        Vector2::new(-1_f64,  1_f64),
        Vector2::new(-1_f64, -1_f64),
        Vector2::new( 1_f64, -1_f64),
    ];
    let expected = vertices;
    let result = vertices_xy.map(|v| rotation * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_direction_xy() {
    let direction = direction();
    let rotation_inv = rotation_inv();
    let expected = Vector2::unit_x();
    let result = rotation_inv * direction.into_inner();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_normal_xy() {
    let normal = normal();
    let rotation_inv = rotation_inv();
    let expected = Vector2::unit_y();
    let result = rotation_inv * normal.into_inner();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_vertices() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix2x2::from_shear(shear_factor, &direction, &normal);
    let vertices = [
        Vector2::new( 1_f64 / f64::sqrt(5_f64),  3_f64 / f64::sqrt(5_f64)),
        Vector2::new(-3_f64 / f64::sqrt(5_f64),  1_f64 / f64::sqrt(5_f64)),
        Vector2::new(-1_f64 / f64::sqrt(5_f64), -3_f64 / f64::sqrt(5_f64)),
        Vector2::new( 3_f64 / f64::sqrt(5_f64), -1_f64 / f64::sqrt(5_f64)),
    ];
    let expected = [
        Vector2::new(
            (2_f64 / f64::sqrt(5_f64)) * (1_f64 + shear_factor) - 1_f64 / f64::sqrt(5_f64),
            (1_f64 / f64::sqrt(5_f64)) * (1_f64 + shear_factor) + 2_f64 / f64::sqrt(5_f64),
        ),
        Vector2::new(
            (2_f64 / f64::sqrt(5_f64)) * (-1_f64 + shear_factor) - 1_f64 / f64::sqrt(5_f64),
            (1_f64 / f64::sqrt(5_f64)) * (-1_f64 + shear_factor) + 2_f64 / f64::sqrt(5_f64),
        ),
        Vector2::new(
            (2_f64 / f64::sqrt(5_f64)) * (-1_f64 - shear_factor) + 1_f64 / f64::sqrt(5_f64),
            (1_f64 / f64::sqrt(5_f64)) * (-1_f64 - shear_factor) - 2_f64 / f64::sqrt(5_f64),
        ),
        Vector2::new(
            (2_f64 / f64::sqrt(5_f64)) * (1_f64 - shear_factor) + 1_f64 / f64::sqrt(5_f64),
            (1_f64 / f64::sqrt(5_f64)) * (1_f64 - shear_factor) - 2_f64 / f64::sqrt(5_f64),
        ),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_matrix() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let expected = Matrix2x2::new(
        1_f64 - (2_f64 / 5_f64) * shear_factor, -(1_f64 / 5_f64) * shear_factor,
        (4_f64 / 5_f64) * shear_factor,          1_f64 + (2_f64 / 5_f64) * shear_factor,
    );
    let result = Matrix2x2::from_shear(shear_factor, &direction, &normal);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_matrix_alternative_method() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let rotation = rotation();
    let rotation_inv = rotation_inv();
    let shear_matrix_xy = shear_matrix_xy();
    let expected = Matrix2x2::from_shear(shear_factor, &direction, &normal);
    let result = rotation * shear_matrix_xy * rotation_inv;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_shearing_plane() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix2x2::from_shear(shear_factor, &direction, &normal);
    let vertices = [
        Vector2::new( 1_f64 / f64::sqrt(5_f64),  1_f64 / (2_f64 * f64::sqrt(5_f64))),
        Vector2::new(-3_f64 / f64::sqrt(5_f64), -3_f64 / (2_f64 * f64::sqrt(5_f64))),
        Vector2::new(-1_f64 / f64::sqrt(5_f64), -1_f64 / (2_f64 * f64::sqrt(5_f64))),
        Vector2::new( 3_f64 / f64::sqrt(5_f64),  3_f64 / (2_f64 * f64::sqrt(5_f64))),
        Vector2::new( 0_f64, 0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
