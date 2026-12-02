use cglinalg_core::{
    Matrix3x3,
    Point2,
    Unit,
    Vector2,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy1() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_affine_shear_xy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32, 1_i32),
        Vector3::new(-1_i32,  1_i32, 1_i32),
        Vector3::new(-1_i32, -1_i32, 1_i32),
        Vector3::new( 1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32 + shear_factor,  1_i32, 1_i32),
        Vector3::new(-1_i32 + shear_factor,  1_i32, 1_i32),
        Vector3::new(-1_i32 - shear_factor, -1_i32, 1_i32),
        Vector3::new( 1_i32 - shear_factor, -1_i32, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy2() {
    let shear_factor = 5_i32;
    let expected = Matrix3x3::new(
        1_i32,        0_i32, 0_i32,
        shear_factor, 1_i32, 0_i32,
        0_i32,        0_i32, 1_i32,
    );
    let result = Matrix3x3::from_affine_shear_xy(shear_factor);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_affine_shear_xy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32, 0_i32, 1_i32),
        Vector3::new(-1_i32, 0_i32, 1_i32),
        Vector3::new( 0_i32, 0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_xy_does_not_change_homogeneous_coordinate() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_affine_shear_xy(shear_factor);
    let unit_z = Vector3::unit_z();
    let expected = unit_z;
    let result = matrix * unit_z;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx1() {
    let shear_factor = 3_i32;
    let matrix = Matrix3x3::from_affine_shear_yx(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32, 1_i32),
        Vector3::new(-1_i32,  1_i32, 1_i32),
        Vector3::new(-1_i32, -1_i32, 1_i32),
        Vector3::new( 1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32,  1_i32 + shear_factor, 1_i32),
        Vector3::new(-1_i32,  1_i32 - shear_factor, 1_i32),
        Vector3::new(-1_i32, -1_i32 - shear_factor, 1_i32),
        Vector3::new( 1_i32, -1_i32 + shear_factor, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx2() {
    let shear_factor = 5_i32;
    let expected = Matrix3x3::new(
        1_i32, shear_factor, 0_i32,
        0_i32, 1_i32,        0_i32,
        0_i32, 0_i32,        1_i32
    );
    let result = Matrix3x3::from_affine_shear_yx(shear_factor);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_shearing_plane() {
    let shear_factor = 3_i32;
    let matrix = Matrix3x3::from_affine_shear_yx(shear_factor);
    let vertices = [
        Vector3::new(0_i32,  1_i32, 1_i32),
        Vector3::new(0_i32, -1_i32, 1_i32),
        Vector3::new(0_i32,  0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_yx_does_not_change_homogeneous_coordinate() {
    let shear_factor = 3_i32;
    let matrix = Matrix3x3::from_affine_shear_yx(shear_factor);
    let unit_z = Vector3::unit_z();
    let expected = unit_z;
    let result = matrix * unit_z;

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_xy() {
    let shear_factor = 5_f64;
    let origin = Point2::new(0_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_x());
    let normal = Unit::from_value(Vector2::unit_y());
    let expected = Matrix3x3::from_affine_shear_xy(shear_factor);
    let result = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_yx() {
    let shear_factor = 5_f64;
    let origin = Point2::new(0_f64, 0_f64);
    let direction = Unit::from_value(Vector2::unit_y());
    let normal = Unit::from_value(Vector2::unit_x());
    let expected = Matrix3x3::from_affine_shear_yx(shear_factor);
    let result = Matrix3x3::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}
