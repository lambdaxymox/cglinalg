use cglinalg_core::{
    Matrix2x2,
    Unit,
    Vector2,
};

#[rustfmt::skip]
#[test]
fn test_from_shear_xy() {
    let shear_factor = 5_i32;
    let matrix = Matrix2x2::from_shear_xy(shear_factor);
    let vertices = [
        Vector2::new( 1_i32,  1_i32),
        Vector2::new(-1_i32,  1_i32),
        Vector2::new(-1_i32, -1_i32),
        Vector2::new( 1_i32, -1_i32),
    ];
    let expected = [
        Vector2::new( 1_i32 + shear_factor,  1_i32),
        Vector2::new(-1_i32 + shear_factor,  1_i32),
        Vector2::new(-1_i32 - shear_factor, -1_i32),
        Vector2::new( 1_i32 - shear_factor, -1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix2x2::from_shear_xy(shear_factor);
    let vertices = [
        Vector2::new( 1_i32, 0_i32),
        Vector2::new( 0_i32, 0_i32),
        Vector2::new(-1_i32, 0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx() {
    let shear_factor = 5_i32;
    let matrix = Matrix2x2::from_shear_yx(shear_factor);
    let vertices = [
        Vector2::new( 1_i32,  1_i32),
        Vector2::new(-1_i32,  1_i32),
        Vector2::new(-1_i32, -1_i32),
        Vector2::new( 1_i32, -1_i32),
    ];
    let expected = [
        Vector2::new( 1_i32,  1_i32 + shear_factor),
        Vector2::new(-1_i32,  1_i32 - shear_factor),
        Vector2::new(-1_i32, -1_i32 - shear_factor),
        Vector2::new( 1_i32, -1_i32 + shear_factor),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix2x2::from_shear_yx(shear_factor);
    let vertices = [
        Vector2::new(0_i32,  1_i32),
        Vector2::new(0_i32,  0_i32),
        Vector2::new(0_i32, -1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_xy() {
    let shear_factor = 7_f64;
    let direction = Unit::from_value(Vector2::unit_x());
    let normal = Unit::from_value(Vector2::unit_y());
    let expected = Matrix2x2::from_shear_xy(shear_factor);
    let result = Matrix2x2::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_yx() {
    let shear_factor = 7_f64;
    let direction = Unit::from_value(Vector2::unit_y());
    let normal = Unit::from_value(Vector2::unit_x());
    let expected = Matrix2x2::from_shear_yx(shear_factor);
    let result = Matrix2x2::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}
