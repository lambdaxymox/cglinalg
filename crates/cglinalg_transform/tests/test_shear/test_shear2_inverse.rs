use cglinalg_core::{
    Point2,
    Unit,
    Vector2,
};
use cglinalg_transform::Shear2;

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_xy(shear_factor);
    let vertices = [
        Point2::new( 1_i32,  1_i32),
        Point2::new(-1_i32,  1_i32),
        Point2::new(-1_i32, -1_i32),
        Point2::new( 1_i32, -1_i32),
    ];
    let expected = [
        Point2::new( 1_i32 - shear_factor,  1_i32),
        Point2::new(-1_i32 - shear_factor,  1_i32),
        Point2::new(-1_i32 + shear_factor, -1_i32),
        Point2::new( 1_i32 + shear_factor, -1_i32),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_xy(shear_factor);
    let vertices = [
        Vector2::new( 1_i32,  1_i32),
        Vector2::new(-1_i32,  1_i32),
        Vector2::new(-1_i32, -1_i32),
        Vector2::new( 1_i32, -1_i32),
    ];
    let expected = [
        Vector2::new( 1_i32 - shear_factor,  1_i32),
        Vector2::new(-1_i32 - shear_factor,  1_i32),
        Vector2::new(-1_i32 + shear_factor, -1_i32),
        Vector2::new( 1_i32 + shear_factor, -1_i32),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_xy(shear_factor);
    let vertices = [
        Point2::new( 1_i32, 0_i32),
        Point2::new( 0_i32, 0_i32),
        Point2::new(-1_i32, 0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_xy(shear_factor);
    let vertices = [
        Vector2::new( 1_i32, 0_i32),
        Vector2::new( 0_i32, 0_i32),
        Vector2::new(-1_i32, 0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_yx(shear_factor);
    let vertices = [
        Point2::new( 1_i32,  1_i32),
        Point2::new(-1_i32,  1_i32),
        Point2::new(-1_i32, -1_i32),
        Point2::new( 1_i32, -1_i32),
    ];
    let expected = [
        Point2::new( 1_i32,  1_i32 - shear_factor),
        Point2::new(-1_i32,  1_i32 + shear_factor),
        Point2::new(-1_i32, -1_i32 + shear_factor),
        Point2::new( 1_i32, -1_i32 - shear_factor),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_yx(shear_factor);
    let vertices = [
        Vector2::new( 1_i32,  1_i32),
        Vector2::new(-1_i32,  1_i32),
        Vector2::new(-1_i32, -1_i32),
        Vector2::new( 1_i32, -1_i32),
    ];
    let expected = [
        Vector2::new( 1_i32,  1_i32 - shear_factor),
        Vector2::new(-1_i32,  1_i32 + shear_factor),
        Vector2::new(-1_i32, -1_i32 + shear_factor),
        Vector2::new( 1_i32, -1_i32 - shear_factor),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_yx(shear_factor);
    let vertices = [
        Point2::new(0_i32,  1_i32),
        Point2::new(0_i32,  0_i32),
        Point2::new(0_i32, -1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear2::from_shear_yx(shear_factor);
    let vertices = [
        Vector2::new(0_i32,  1_i32),
        Vector2::new(0_i32,  0_i32),
        Vector2::new(0_i32, -1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_xy_inverse() {
    let shear_factor = 7_f64;
    let direction = Unit::from_value(Vector2::unit_x());
    let normal = Unit::from_value(Vector2::unit_y());
    let shear = Shear2::from_shear(shear_factor, &direction, &normal);
    let expected = Shear2::from_shear_xy(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_yx_inverse() {
    let shear_factor = 7_f64;
    let direction = Unit::from_value(Vector2::unit_y());
    let normal = Unit::from_value(Vector2::unit_x());
    let shear = Shear2::from_shear(shear_factor, &direction, &normal);
    let expected = Shear2::from_shear_yx(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_identity_shear_inverse_point() {
    let shear = Shear2::identity();
    let vertices = [
        Point2::new( 0_f64,  0_f64),
        Point2::new( 0_f64,  1_f64),
        Point2::new( 1_f64,  0_f64),
        Point2::new( 1_f64,  1_f64),
        Point2::new( 0_f64, -1_f64),
        Point2::new(-1_f64,  0_f64),
        Point2::new(-1_f64, -1_f64),
        Point2::new( 1_f64, -1_f64),
        Point2::new(-1_f64,  1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_identity_shear_inverse_vector() {
    let shear = Shear2::identity();
    let vertices = [
        Vector2::new( 0_f64,  0_f64),
        Vector2::new( 0_f64,  1_f64),
        Vector2::new( 1_f64,  0_f64),
        Vector2::new( 1_f64,  1_f64),
        Vector2::new( 0_f64, -1_f64),
        Vector2::new(-1_f64,  0_f64),
        Vector2::new(-1_f64, -1_f64),
        Vector2::new( 1_f64, -1_f64),
        Vector2::new(-1_f64,  1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_xy_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector2::unit_x());
    let normal = Unit::from_value(Vector2::unit_y());
    let shear = Shear2::from_shear(shear_factor, &direction, &normal);
    let shear_inv = shear.inverse();
    let expected = 3_f64;
    let result = shear_inv.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_yx_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector2::unit_y());
    let normal = Unit::from_value(Vector2::unit_x());
    let shear = Shear2::from_shear(shear_factor, &direction, &normal);
    let shear_inv = shear.inverse();
    let expected = 3_f64;
    let result = shear_inv.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector2::new(
        -f64::sqrt(9_f64 / 13_f64),
        -f64::sqrt(4_f64 / 13_f64)
    ));
    let normal = Unit::from_value(Vector2::new(
         f64::sqrt(4_f64 / 13_f64),
        -f64::sqrt(9_f64 / 13_f64)
    ));
    let shear = Shear2::from_shear(shear_factor, &direction, &normal);
    let shear_inv = shear.inverse();
    let expected = 3_f64;
    let result = shear_inv.to_affine_matrix().trace();

    assert_eq!(result, expected);
}
