use cglinalg_core::{
    Point3,
    Unit,
    Vector3,
};
use cglinalg_transform::Shear3;

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64, -1_f64, -1_f64),
        Point3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Point3::new( 1_f64 + shear_factor,  1_f64,  1_f64),
        Point3::new(-1_f64 + shear_factor,  1_f64,  1_f64),
        Point3::new(-1_f64 - shear_factor, -1_f64,  1_f64),
        Point3::new( 1_f64 - shear_factor, -1_f64,  1_f64),
        Point3::new( 1_f64 + shear_factor,  1_f64, -1_f64),
        Point3::new(-1_f64 + shear_factor,  1_f64, -1_f64),
        Point3::new(-1_f64 - shear_factor, -1_f64, -1_f64),
        Point3::new( 1_f64 - shear_factor, -1_f64, -1_f64),
    ];
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64 + shear_factor,  1_f64,  1_f64),
        Vector3::new(-1_f64 + shear_factor,  1_f64,  1_f64),
        Vector3::new(-1_f64 - shear_factor, -1_f64,  1_f64),
        Vector3::new( 1_f64 - shear_factor, -1_f64,  1_f64),
        Vector3::new( 1_f64 + shear_factor,  1_f64, -1_f64),
        Vector3::new(-1_f64 + shear_factor,  1_f64, -1_f64),
        Vector3::new(-1_f64 - shear_factor, -1_f64, -1_f64),
        Vector3::new( 1_f64 - shear_factor, -1_f64, -1_f64),
    ];
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_shearing_plane_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64, 0_f64,  1_f64),
        Point3::new(-1_f64, 0_f64,  1_f64),
        Point3::new(-1_f64, 0_f64, -1_f64),
        Point3::new( 1_f64, 0_f64, -1_f64),
        Point3::new( 0_f64, 0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xy_shearing_plane_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64, 0_f64,  1_f64),
        Vector3::new(-1_f64, 0_f64,  1_f64),
        Vector3::new(-1_f64, 0_f64, -1_f64),
        Vector3::new( 1_f64, 0_f64, -1_f64),
        Vector3::new( 0_f64, 0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64, -1_f64, -1_f64),
        Point3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Point3::new( 1_f64 + shear_factor,  1_f64,  1_f64),
        Point3::new(-1_f64 + shear_factor,  1_f64,  1_f64),
        Point3::new(-1_f64 + shear_factor, -1_f64,  1_f64),
        Point3::new( 1_f64 + shear_factor, -1_f64,  1_f64),
        Point3::new( 1_f64 - shear_factor,  1_f64, -1_f64),
        Point3::new(-1_f64 - shear_factor,  1_f64, -1_f64),
        Point3::new(-1_f64 - shear_factor, -1_f64, -1_f64),
        Point3::new( 1_f64 - shear_factor, -1_f64, -1_f64),
    ];
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64 + shear_factor,  1_f64,  1_f64),
        Vector3::new(-1_f64 + shear_factor,  1_f64,  1_f64),
        Vector3::new(-1_f64 + shear_factor, -1_f64,  1_f64),
        Vector3::new( 1_f64 + shear_factor, -1_f64,  1_f64),
        Vector3::new( 1_f64 - shear_factor,  1_f64, -1_f64),
        Vector3::new(-1_f64 - shear_factor,  1_f64, -1_f64),
        Vector3::new(-1_f64 - shear_factor, -1_f64, -1_f64),
        Vector3::new( 1_f64 - shear_factor, -1_f64, -1_f64),
    ];
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz_shearing_plane_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64,  0_f64),
        Point3::new(-1_f64,  1_f64,  0_f64),
        Point3::new(-1_f64, -1_f64,  0_f64),
        Point3::new( 1_f64, -1_f64,  0_f64),
        Point3::new( 0_f64,  0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_xz_shearing_plane_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64,  0_f64),
        Vector3::new(-1_f64,  1_f64,  0_f64),
        Vector3::new(-1_f64, -1_f64,  0_f64),
        Vector3::new( 1_f64, -1_f64,  0_f64),
        Vector3::new( 0_f64,  0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64, -1_f64, -1_f64),
        Point3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Point3::new( 1_f64,  1_f64 + shear_factor,  1_f64),
        Point3::new(-1_f64,  1_f64 - shear_factor,  1_f64),
        Point3::new(-1_f64, -1_f64 - shear_factor,  1_f64),
        Point3::new( 1_f64, -1_f64 + shear_factor,  1_f64),
        Point3::new( 1_f64,  1_f64 + shear_factor, -1_f64),
        Point3::new(-1_f64,  1_f64 - shear_factor, -1_f64),
        Point3::new(-1_f64, -1_f64 - shear_factor, -1_f64),
        Point3::new( 1_f64, -1_f64 + shear_factor, -1_f64),
    ];
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64,  1_f64 + shear_factor,  1_f64),
        Vector3::new(-1_f64,  1_f64 - shear_factor,  1_f64),
        Vector3::new(-1_f64, -1_f64 - shear_factor,  1_f64),
        Vector3::new( 1_f64, -1_f64 + shear_factor,  1_f64),
        Vector3::new( 1_f64,  1_f64 + shear_factor, -1_f64),
        Vector3::new(-1_f64,  1_f64 - shear_factor, -1_f64),
        Vector3::new(-1_f64, -1_f64 - shear_factor, -1_f64),
        Vector3::new( 1_f64, -1_f64 + shear_factor, -1_f64),
    ];
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_shearing_plane_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new(0_f64,  1_f64,  1_f64),
        Point3::new(0_f64, -1_f64,  1_f64),
        Point3::new(0_f64,  1_f64, -1_f64),
        Point3::new(0_f64, -1_f64, -1_f64),
        Point3::new(0_f64,  0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yx_shearing_plane_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new(0_f64,  1_f64,  1_f64),
        Vector3::new(0_f64, -1_f64,  1_f64),
        Vector3::new(0_f64,  1_f64, -1_f64),
        Vector3::new(0_f64, -1_f64, -1_f64),
        Vector3::new(0_f64,  0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64, -1_f64, -1_f64),
        Point3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Point3::new( 1_f64,  1_f64 + shear_factor,  1_f64),
        Point3::new(-1_f64,  1_f64 + shear_factor,  1_f64),
        Point3::new(-1_f64, -1_f64 + shear_factor,  1_f64),
        Point3::new( 1_f64, -1_f64 + shear_factor,  1_f64),
        Point3::new( 1_f64,  1_f64 - shear_factor, -1_f64),
        Point3::new(-1_f64,  1_f64 - shear_factor, -1_f64),
        Point3::new(-1_f64, -1_f64 - shear_factor, -1_f64),
        Point3::new( 1_f64, -1_f64 - shear_factor, -1_f64),
    ];
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64,  1_f64 + shear_factor,  1_f64),
        Vector3::new(-1_f64,  1_f64 + shear_factor,  1_f64),
        Vector3::new(-1_f64, -1_f64 + shear_factor,  1_f64),
        Vector3::new( 1_f64, -1_f64 + shear_factor,  1_f64),
        Vector3::new( 1_f64,  1_f64 - shear_factor, -1_f64),
        Vector3::new(-1_f64,  1_f64 - shear_factor, -1_f64),
        Vector3::new(-1_f64, -1_f64 - shear_factor, -1_f64),
        Vector3::new( 1_f64, -1_f64 - shear_factor, -1_f64),
    ];
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz_shearing_plane_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64, 0_f64),
        Point3::new(-1_f64,  1_f64, 0_f64),
        Point3::new(-1_f64, -1_f64, 0_f64),
        Point3::new( 1_f64, -1_f64, 0_f64),
        Point3::new( 0_f64,  0_f64, 0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_yz_shearing_plane_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 2_f64, 0_f64);
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64, 0_f64),
        Vector3::new(-1_f64,  1_f64, 0_f64),
        Vector3::new(-1_f64, -1_f64, 0_f64),
        Vector3::new( 1_f64, -1_f64, 0_f64),
        Vector3::new( 0_f64,  0_f64, 0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64, -1_f64, -1_f64),
        Point3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Point3::new( 1_f64,  1_f64,  1_f64 + shear_factor),
        Point3::new(-1_f64,  1_f64,  1_f64 - shear_factor),
        Point3::new(-1_f64, -1_f64,  1_f64 - shear_factor),
        Point3::new( 1_f64, -1_f64,  1_f64 + shear_factor),
        Point3::new( 1_f64,  1_f64, -1_f64 + shear_factor),
        Point3::new(-1_f64,  1_f64, -1_f64 - shear_factor),
        Point3::new(-1_f64, -1_f64, -1_f64 - shear_factor),
        Point3::new( 1_f64, -1_f64, -1_f64 + shear_factor),
    ];
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64,  1_f64,  1_f64 + shear_factor),
        Vector3::new(-1_f64,  1_f64,  1_f64 - shear_factor),
        Vector3::new(-1_f64, -1_f64,  1_f64 - shear_factor),
        Vector3::new( 1_f64, -1_f64,  1_f64 + shear_factor),
        Vector3::new( 1_f64,  1_f64, -1_f64 + shear_factor),
        Vector3::new(-1_f64,  1_f64, -1_f64 - shear_factor),
        Vector3::new(-1_f64, -1_f64, -1_f64 - shear_factor),
        Vector3::new( 1_f64, -1_f64, -1_f64 + shear_factor),
    ];
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx_shearing_plane_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new(0_f64,  1_f64,  1_f64),
        Point3::new(0_f64, -1_f64,  1_f64),
        Point3::new(0_f64, -1_f64, -1_f64),
        Point3::new(0_f64,  1_f64, -1_f64),
        Point3::new(0_f64,  0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zx_shearing_plane_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(0_f64, 2_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new(0_f64,  1_f64,  1_f64),
        Vector3::new(0_f64, -1_f64,  1_f64),
        Vector3::new(0_f64, -1_f64, -1_f64),
        Vector3::new(0_f64,  1_f64, -1_f64),
        Vector3::new(0_f64,  0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64,  1_f64,  1_f64),
        Point3::new(-1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64,  1_f64, -1_f64),
        Point3::new(-1_f64, -1_f64, -1_f64),
        Point3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Point3::new( 1_f64,  1_f64,  1_f64 + shear_factor),
        Point3::new(-1_f64,  1_f64,  1_f64 + shear_factor),
        Point3::new(-1_f64, -1_f64,  1_f64 - shear_factor),
        Point3::new( 1_f64, -1_f64,  1_f64 - shear_factor),
        Point3::new( 1_f64,  1_f64, -1_f64 + shear_factor),
        Point3::new(-1_f64,  1_f64, -1_f64 + shear_factor),
        Point3::new(-1_f64, -1_f64, -1_f64 - shear_factor),
        Point3::new( 1_f64, -1_f64, -1_f64 - shear_factor),
    ];
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = [
        Vector3::new( 1_f64,  1_f64,  1_f64 + shear_factor),
        Vector3::new(-1_f64,  1_f64,  1_f64 + shear_factor),
        Vector3::new(-1_f64, -1_f64,  1_f64 - shear_factor),
        Vector3::new( 1_f64, -1_f64,  1_f64 - shear_factor),
        Vector3::new( 1_f64,  1_f64, -1_f64 + shear_factor),
        Vector3::new(-1_f64,  1_f64, -1_f64 + shear_factor),
        Vector3::new(-1_f64, -1_f64, -1_f64 - shear_factor),
        Vector3::new( 1_f64, -1_f64, -1_f64 - shear_factor),
    ];
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy_shearing_plane_point() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Point3::new( 1_f64, 0_f64,  1_f64),
        Point3::new(-1_f64, 0_f64,  1_f64),
        Point3::new(-1_f64, 0_f64, -1_f64),
        Point3::new( 1_f64, 0_f64, -1_f64),
        Point3::new( 0_f64, 0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_zy_shearing_plane_vector() {
    let shear_factor = 11_f64;
    let origin = Point3::new(2_f64, 0_f64, 2_f64);
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector3::new( 1_f64, 0_f64,  1_f64),
        Vector3::new(-1_f64, 0_f64,  1_f64),
        Vector3::new(-1_f64, 0_f64, -1_f64),
        Vector3::new( 1_f64, 0_f64, -1_f64),
        Vector3::new( 0_f64, 0_f64,  0_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.apply_vector(&v));

    assert_eq!(result, expected);
}
