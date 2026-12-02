use cglinalg_core::{
    Matrix4x4,
    Point3,
    Unit,
    Vector3,
    Vector4,
};

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_xy(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector4::new( 1_i32 + shear_factor,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32 + shear_factor,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32 - shear_factor, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32 - shear_factor, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32 + shear_factor,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32 + shear_factor,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32 - shear_factor, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32 - shear_factor, -1_i32, -1_i32, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_shearing_plane() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_xy(shear_factor);
    let vertices = [
        Vector4::new( 1_i32, 0_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, 0_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, 0_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, 0_i32, -1_i32, 1_i32),
        Vector4::new( 0_i32, 0_i32,  0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_xy_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_xy(shear_factor);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_xz(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector4::new( 1_i32 + shear_factor,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32 + shear_factor,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32 + shear_factor, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32 + shear_factor, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32 - shear_factor,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32 - shear_factor,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32 - shear_factor, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32 - shear_factor, -1_i32, -1_i32, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz_shearing_plane() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_xz(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32, 0_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, 0_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, 0_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, 0_i32, 1_i32),
        Vector4::new( 0_i32,  0_i32, 0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_xz_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_xz(shear_factor);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_yx(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector4::new( 1_i32,  1_i32 + shear_factor,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32 - shear_factor,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32 - shear_factor,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32 + shear_factor,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32 + shear_factor, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32 - shear_factor, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32 - shear_factor, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32 + shear_factor, -1_i32, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_shearing_plane() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_yx(shear_factor);
    let vertices = [
        Vector4::new(0_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(0_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new(0_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(0_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new(0_i32,  0_i32,  0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_yx_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_yx(shear_factor);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_yz(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector4::new( 1_i32,  1_i32 + shear_factor,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32 + shear_factor,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32 + shear_factor,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32 + shear_factor,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32 - shear_factor, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32 - shear_factor, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32 - shear_factor, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32 - shear_factor, -1_i32, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz_shearing_plane() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_yz(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32, 0_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, 0_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, 0_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, 0_i32, 1_i32),
        Vector4::new( 0_i32,  0_i32, 0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_yz_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_yz(shear_factor);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_zx(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector4::new( 1_i32,  1_i32,  1_i32 + shear_factor, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32 - shear_factor, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32 - shear_factor, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32 + shear_factor, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32 + shear_factor, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32 - shear_factor, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32 - shear_factor, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32 + shear_factor, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx_shearing_plane() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_zx(shear_factor);
    let vertices = [
        Vector4::new(0_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(0_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new(0_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new(0_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(0_i32,  0_i32,  0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_zx_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_zx(shear_factor);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_zy(shear_factor);
    let vertices = [
        Vector4::new( 1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32, 1_i32),
    ];
    let expected = [
        Vector4::new( 1_i32,  1_i32,  1_i32 + shear_factor, 1_i32),
        Vector4::new(-1_i32,  1_i32,  1_i32 + shear_factor, 1_i32),
        Vector4::new(-1_i32, -1_i32,  1_i32 - shear_factor, 1_i32),
        Vector4::new( 1_i32, -1_i32,  1_i32 - shear_factor, 1_i32),
        Vector4::new( 1_i32,  1_i32, -1_i32 + shear_factor, 1_i32),
        Vector4::new(-1_i32,  1_i32, -1_i32 + shear_factor, 1_i32),
        Vector4::new(-1_i32, -1_i32, -1_i32 - shear_factor, 1_i32),
        Vector4::new( 1_i32, -1_i32, -1_i32 - shear_factor, 1_i32),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy_shearing_plane() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_zy(shear_factor);
    let vertices = [
        Vector4::new( 1_i32, 0_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, 0_i32,  1_i32, 1_i32),
        Vector4::new(-1_i32, 0_i32, -1_i32, 1_i32),
        Vector4::new( 1_i32, 0_i32, -1_i32, 1_i32),
        Vector4::new( 0_i32, 0_i32,  0_i32, 1_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_zy_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_i32;
    let matrix = Matrix4x4::from_affine_shear_zy(shear_factor);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_xy() {
    let shear_factor = 19_f64;
    let origin = Point3::origin();
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let expected = Matrix4x4::from_affine_shear_xy(shear_factor);
    let result = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_xz() {
    let shear_factor = 19_f64;
    let origin = Point3::origin();
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let expected = Matrix4x4::from_affine_shear_xz(shear_factor);
    let result = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_yx() {
    let shear_factor = 19_f64;
    let origin = Point3::origin();
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let expected = Matrix4x4::from_affine_shear_yx(shear_factor);
    let result = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_yz() {
    let shear_factor = 19_f64;
    let origin = Point3::origin();
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let expected = Matrix4x4::from_affine_shear_yz(shear_factor);
    let result = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_zx() {
    let shear_factor = 19_f64;
    let origin = Point3::origin();
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let expected = Matrix4x4::from_affine_shear_zx(shear_factor);
    let result = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_from_affine_shear_zy() {
    let shear_factor = 19_f64;
    let origin = Point3::origin();
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let expected = Matrix4x4::from_affine_shear_zy(shear_factor);
    let result = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_eq!(result, expected);
}
