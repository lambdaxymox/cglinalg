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
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector4::new( 1_f64 + shear_factor,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64 + shear_factor,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64 - shear_factor, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64 - shear_factor, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64 + shear_factor,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64 + shear_factor,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64 - shear_factor, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64 - shear_factor, -1_f64, -1_f64, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_shearing_plane() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64, 0_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, 0_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, 0_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, 0_f64, -1_f64, 1_f64),
        Vector4::new( 0_f64, 0_f64,  0_f64, 1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_xy_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector4::new( 1_f64 + shear_factor,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64 + shear_factor,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64 + shear_factor, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64 + shear_factor, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64 - shear_factor,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64 - shear_factor,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64 - shear_factor, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64 - shear_factor, -1_f64, -1_f64, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz_shearing_plane() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64, 0_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, 0_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, 0_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, 0_f64, 1_f64),
        Vector4::new( 0_f64,  0_f64, 0_f64, 1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_xz_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector4::new( 1_f64,  1_f64 + shear_factor,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64 - shear_factor,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64 - shear_factor,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64 + shear_factor,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64 + shear_factor, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64 - shear_factor, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64 - shear_factor, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64 + shear_factor, -1_f64, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_shearing_plane() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new(0_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(0_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new(0_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(0_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new(0_f64,  0_f64,  0_f64, 1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_yx_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector4::new( 1_f64,  1_f64 + shear_factor,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64 + shear_factor,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64 + shear_factor,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64 + shear_factor,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64 - shear_factor, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64 - shear_factor, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64 - shear_factor, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64 - shear_factor, -1_f64, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz_shearing_plane() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64, 0_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, 0_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, 0_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, 0_f64, 1_f64),
        Vector4::new( 0_f64,  0_f64, 0_f64, 1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_yz_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector4::new( 1_f64,  1_f64,  1_f64 + shear_factor, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64 - shear_factor, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64 - shear_factor, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64 + shear_factor, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64 + shear_factor, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64 - shear_factor, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64 - shear_factor, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64 + shear_factor, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx_shearing_plane() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new(0_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(0_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new(0_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new(0_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(0_f64,  0_f64,  0_f64, 1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_zx_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64, 1_f64),
    ];
    let expected = [
        Vector4::new( 1_f64,  1_f64,  1_f64 + shear_factor, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64 + shear_factor, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64 - shear_factor, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64 - shear_factor, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64 + shear_factor, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64 + shear_factor, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64 - shear_factor, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64 - shear_factor, 1_f64),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy_shearing_plane() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new( 1_f64, 0_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, 0_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, 0_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, 0_f64, -1_f64, 1_f64),
        Vector4::new( 0_f64, 0_f64,  0_f64, 1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_zy_does_not_change_homogeneous_coordinate() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let unit_w = Vector4::unit_w();
    let expected = unit_w;
    let result = matrix * unit_w;

    assert_eq!(result, expected);
}
