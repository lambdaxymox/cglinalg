use cglinalg_core::{
    Matrix3x3,
    Unit,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_from_shear_xy() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_xy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32, -1_i32, -1_i32),
        Vector3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32 + shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 + shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 - shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 - shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 + shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 + shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 - shear_factor, -1_i32, -1_i32),
        Vector3::new( 1_i32 - shear_factor, -1_i32, -1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_xy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32, -1_i32),
        Vector3::new( 1_i32, 0_i32, -1_i32),
        Vector3::new( 0_i32, 0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xz() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_xz(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32, -1_i32, -1_i32),
        Vector3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32 + shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 + shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 + shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 + shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 - shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 - shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 - shear_factor, -1_i32, -1_i32),
        Vector3::new( 1_i32 - shear_factor, -1_i32, -1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xz_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_xz(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32, 0_i32),
        Vector3::new(-1_i32,  1_i32, 0_i32),
        Vector3::new(-1_i32, -1_i32, 0_i32),
        Vector3::new( 1_i32, -1_i32, 0_i32),
        Vector3::new( 0_i32,  0_i32, 0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_yx(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32, -1_i32, -1_i32),
        Vector3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32,  1_i32 + shear_factor,  1_i32),
        Vector3::new(-1_i32,  1_i32 - shear_factor,  1_i32),
        Vector3::new(-1_i32, -1_i32 - shear_factor,  1_i32),
        Vector3::new( 1_i32, -1_i32 + shear_factor,  1_i32),
        Vector3::new( 1_i32,  1_i32 + shear_factor, -1_i32),
        Vector3::new(-1_i32,  1_i32 - shear_factor, -1_i32),
        Vector3::new(-1_i32, -1_i32 - shear_factor, -1_i32),
        Vector3::new( 1_i32, -1_i32 + shear_factor, -1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_yx(shear_factor);
    let vertices = [
        Vector3::new(0_i32,  1_i32,  1_i32),
        Vector3::new(0_i32, -1_i32,  1_i32),
        Vector3::new(0_i32,  1_i32, -1_i32),
        Vector3::new(0_i32, -1_i32, -1_i32),
        Vector3::new(0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yz() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_yz(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32, -1_i32, -1_i32),
        Vector3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32,  1_i32 + shear_factor,  1_i32),
        Vector3::new(-1_i32,  1_i32 + shear_factor,  1_i32),
        Vector3::new(-1_i32, -1_i32 + shear_factor,  1_i32),
        Vector3::new( 1_i32, -1_i32 + shear_factor,  1_i32),
        Vector3::new( 1_i32,  1_i32 - shear_factor, -1_i32),
        Vector3::new(-1_i32,  1_i32 - shear_factor, -1_i32),
        Vector3::new(-1_i32, -1_i32 - shear_factor, -1_i32),
        Vector3::new( 1_i32, -1_i32 - shear_factor, -1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yz_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_yz(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32, 0_i32),
        Vector3::new(-1_i32,  1_i32, 0_i32),
        Vector3::new(-1_i32, -1_i32, 0_i32),
        Vector3::new( 1_i32, -1_i32, 0_i32),
        Vector3::new( 0_i32,  0_i32, 0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zx() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_zx(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32, -1_i32, -1_i32),
        Vector3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32,  1_i32,  1_i32 + shear_factor),
        Vector3::new(-1_i32,  1_i32,  1_i32 - shear_factor),
        Vector3::new(-1_i32, -1_i32,  1_i32 - shear_factor),
        Vector3::new( 1_i32, -1_i32,  1_i32 + shear_factor),
        Vector3::new( 1_i32,  1_i32, -1_i32 + shear_factor),
        Vector3::new(-1_i32,  1_i32, -1_i32 - shear_factor),
        Vector3::new(-1_i32, -1_i32, -1_i32 - shear_factor),
        Vector3::new( 1_i32, -1_i32, -1_i32 + shear_factor),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zx_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_zx(shear_factor);
    let vertices = [
        Vector3::new(0_i32,  1_i32,  1_i32),
        Vector3::new(0_i32, -1_i32,  1_i32),
        Vector3::new(0_i32, -1_i32, -1_i32),
        Vector3::new(0_i32,  1_i32, -1_i32),
        Vector3::new(0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zy() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_zy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32,  1_i32,  1_i32),
        Vector3::new(-1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32, -1_i32,  1_i32),
        Vector3::new( 1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32,  1_i32, -1_i32),
        Vector3::new(-1_i32, -1_i32, -1_i32),
        Vector3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Vector3::new( 1_i32,  1_i32,  1_i32 + shear_factor),
        Vector3::new(-1_i32,  1_i32,  1_i32 + shear_factor),
        Vector3::new(-1_i32, -1_i32,  1_i32 - shear_factor),
        Vector3::new( 1_i32, -1_i32,  1_i32 - shear_factor),
        Vector3::new( 1_i32,  1_i32, -1_i32 + shear_factor),
        Vector3::new(-1_i32,  1_i32, -1_i32 + shear_factor),
        Vector3::new(-1_i32, -1_i32, -1_i32 - shear_factor),
        Vector3::new( 1_i32, -1_i32, -1_i32 - shear_factor),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zy_shearing_plane() {
    let shear_factor = 5_i32;
    let matrix = Matrix3x3::from_shear_zy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32, -1_i32),
        Vector3::new( 1_i32, 0_i32, -1_i32),
        Vector3::new( 0_i32, 0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_xy() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let expected = Matrix3x3::from_shear_xy(shear_factor);
    let result = Matrix3x3::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_xz() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let expected = Matrix3x3::from_shear_xz(shear_factor);
    let result = Matrix3x3::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_yx() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let expected = Matrix3x3::from_shear_yx(shear_factor);
    let result = Matrix3x3::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_yz() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let expected = Matrix3x3::from_shear_yz(shear_factor);
    let result = Matrix3x3::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_zx() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let expected = Matrix3x3::from_shear_zx(shear_factor);
    let result = Matrix3x3::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_from_shear_zy() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let expected = Matrix3x3::from_shear_zy(shear_factor);
    let result = Matrix3x3::from_shear(shear_factor, &direction, &normal);

    assert_eq!(result, expected);
}
