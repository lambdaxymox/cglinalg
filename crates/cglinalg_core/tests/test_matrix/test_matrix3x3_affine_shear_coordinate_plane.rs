use cglinalg_core::{
    Matrix3x3,
    Point2,
    Unit,
    Vector2,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy() {
    let shear_factor = 7_f64;
    let origin = Point2::new(-2_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_x());
    let normal = Unit::from_value(Vector2::unit_y());
    let matrix = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64, 1_f64),
        Vector3::new(-1_f64,  1_f64, 1_f64),
        Vector3::new(-1_f64, -1_f64, 1_f64),
        Vector3::new( 1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64 + shear_factor,  1_f64, 1_f64),
        Vector3::new(-1_f64 + shear_factor,  1_f64, 1_f64),
        Vector3::new(-1_f64 - shear_factor, -1_f64, 1_f64),
        Vector3::new( 1_f64 - shear_factor, -1_f64, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_matrix() {
    let shear_factor = 7_f64;
    let origin = Point2::new(-2_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_x());
    let normal = Unit::from_value(Vector2::unit_y());
    let expected = Matrix3x3::new(
        1_f64,        0_f64, 0_f64,
        shear_factor, 1_f64, 0_f64,
        0_f64,        0_f64, 1_f64
    );
    let result = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_shearing_plane() {
    let shear_factor = 7_f64;
    let origin = Point2::new(-2_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_x());
    let normal = Unit::from_value(Vector2::unit_y());
    let matrix = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64, 0_f64, 1_f64),
        Vector3::new(-1_f64, 0_f64, 1_f64),
        Vector3::new( 0_f64, 0_f64, 0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx() {
    let shear_factor = 7_f64;
    let origin = Point2::new(-2_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_y());
    let normal = Unit::from_value(Vector2::unit_x());
    let matrix = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64, 1_f64),
        Vector3::new(-1_f64,  1_f64, 1_f64),
        Vector3::new(-1_f64, -1_f64, 1_f64),
        Vector3::new( 1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64,  1_f64 + 3_f64 * shear_factor, 1_f64),
        Vector3::new(-1_f64,  1_f64 + shear_factor,         1_f64),
        Vector3::new(-1_f64, -1_f64 + shear_factor,         1_f64),
        Vector3::new( 1_f64, -1_f64 + 3_f64 * shear_factor, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_matrix() {
    let shear_factor = 7_f64;
    let origin = Point2::new(-2_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_y());
    let normal = Unit::from_value(Vector2::unit_x());
    let expected = Matrix3x3::new(
        1_f64,  shear_factor,             0_f64,
        0_f64,  1_f64,                    0_f64,
        0_f64, -origin[0] * shear_factor, 1_f64
    );
    let result = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_shearing_plane() {
    let shear_factor = 7_f64;
    let origin = Point2::new(-2_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_y());
    let normal = Unit::from_value(Vector2::unit_x());
    let matrix = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new(-2_f64,  1_f64, 1_f64),
        Vector3::new(-2_f64, -1_f64, 1_f64),
        Vector3::new(-2_f64,  0_f64, 1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}
