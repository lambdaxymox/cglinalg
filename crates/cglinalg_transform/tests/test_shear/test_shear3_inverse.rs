use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Point3,
    Unit,
    Vector3,
};
use cglinalg_transform::Shear3;

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xy(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32, -1_i32, -1_i32),
        Point3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Point3::new( 1_i32 - shear_factor,  1_i32,  1_i32),
        Point3::new(-1_i32 - shear_factor,  1_i32,  1_i32),
        Point3::new(-1_i32 + shear_factor, -1_i32,  1_i32),
        Point3::new( 1_i32 + shear_factor, -1_i32,  1_i32),
        Point3::new( 1_i32 - shear_factor,  1_i32, -1_i32),
        Point3::new(-1_i32 - shear_factor,  1_i32, -1_i32),
        Point3::new(-1_i32 + shear_factor, -1_i32, -1_i32),
        Point3::new( 1_i32 + shear_factor, -1_i32, -1_i32),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xy(shear_factor);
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
        Vector3::new( 1_i32 - shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 - shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 + shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 + shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 - shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 - shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 + shear_factor, -1_i32, -1_i32),
        Vector3::new( 1_i32 + shear_factor, -1_i32, -1_i32),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xy(shear_factor);
    let vertices = [
        Point3::new( 1_i32, 0_i32,  1_i32),
        Point3::new(-1_i32, 0_i32,  1_i32),
        Point3::new(-1_i32, 0_i32, -1_i32),
        Point3::new( 1_i32, 0_i32, -1_i32),
        Point3::new( 0_i32, 0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xy_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32, -1_i32),
        Vector3::new( 1_i32, 0_i32, -1_i32),
        Vector3::new( 0_i32, 0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xz_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xz(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32, -1_i32, -1_i32),
        Point3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Point3::new( 1_i32 - shear_factor,  1_i32,  1_i32),
        Point3::new(-1_i32 - shear_factor,  1_i32,  1_i32),
        Point3::new(-1_i32 - shear_factor, -1_i32,  1_i32),
        Point3::new( 1_i32 - shear_factor, -1_i32,  1_i32),
        Point3::new( 1_i32 + shear_factor,  1_i32, -1_i32),
        Point3::new(-1_i32 + shear_factor,  1_i32, -1_i32),
        Point3::new(-1_i32 + shear_factor, -1_i32, -1_i32),
        Point3::new( 1_i32 + shear_factor, -1_i32, -1_i32),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xz_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xz(shear_factor);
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
        Vector3::new( 1_i32 - shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 - shear_factor,  1_i32,  1_i32),
        Vector3::new(-1_i32 - shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 - shear_factor, -1_i32,  1_i32),
        Vector3::new( 1_i32 + shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 + shear_factor,  1_i32, -1_i32),
        Vector3::new(-1_i32 + shear_factor, -1_i32, -1_i32),
        Vector3::new( 1_i32 + shear_factor, -1_i32, -1_i32),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));
    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xz_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xz(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32,  0_i32),
        Point3::new(-1_i32,  1_i32,  0_i32),
        Point3::new(-1_i32, -1_i32,  0_i32),
        Point3::new( 1_i32, -1_i32,  0_i32),
        Point3::new( 0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_xz_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_xz(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32,  0_i32),
        Vector3::new(-1_i32,  1_i32,  0_i32),
        Vector3::new(-1_i32, -1_i32,  0_i32),
        Vector3::new( 1_i32, -1_i32,  0_i32),
        Vector3::new( 0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yx(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32, -1_i32, -1_i32),
        Point3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Point3::new( 1_i32,  1_i32 - shear_factor,  1_i32),
        Point3::new(-1_i32,  1_i32 + shear_factor,  1_i32),
        Point3::new(-1_i32, -1_i32 + shear_factor,  1_i32),
        Point3::new( 1_i32, -1_i32 - shear_factor,  1_i32),
        Point3::new( 1_i32,  1_i32 - shear_factor, -1_i32),
        Point3::new(-1_i32,  1_i32 + shear_factor, -1_i32),
        Point3::new(-1_i32, -1_i32 + shear_factor, -1_i32),
        Point3::new( 1_i32, -1_i32 - shear_factor, -1_i32),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yx(shear_factor);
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
        Vector3::new( 1_i32,  1_i32 - shear_factor,  1_i32),
        Vector3::new(-1_i32,  1_i32 + shear_factor,  1_i32),
        Vector3::new(-1_i32, -1_i32 + shear_factor,  1_i32),
        Vector3::new( 1_i32, -1_i32 - shear_factor,  1_i32),
        Vector3::new( 1_i32,  1_i32 - shear_factor, -1_i32),
        Vector3::new(-1_i32,  1_i32 + shear_factor, -1_i32),
        Vector3::new(-1_i32, -1_i32 + shear_factor, -1_i32),
        Vector3::new( 1_i32, -1_i32 - shear_factor, -1_i32),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yx(shear_factor);
    let vertices = [
        Point3::new(0_i32,  1_i32,  1_i32),
        Point3::new(0_i32, -1_i32,  1_i32),
        Point3::new(0_i32,  1_i32, -1_i32),
        Point3::new(0_i32, -1_i32, -1_i32),
        Point3::new(0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yx_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yx(shear_factor);
    let vertices = [
        Vector3::new(0_i32,  1_i32,  1_i32),
        Vector3::new(0_i32, -1_i32,  1_i32),
        Vector3::new(0_i32,  1_i32, -1_i32),
        Vector3::new(0_i32, -1_i32, -1_i32),
        Vector3::new(0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yz_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yz(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32, -1_i32, -1_i32),
        Point3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Point3::new( 1_i32,  1_i32 - shear_factor,  1_i32),
        Point3::new(-1_i32,  1_i32 - shear_factor,  1_i32),
        Point3::new(-1_i32, -1_i32 - shear_factor,  1_i32),
        Point3::new( 1_i32, -1_i32 - shear_factor,  1_i32),
        Point3::new( 1_i32,  1_i32 + shear_factor, -1_i32),
        Point3::new(-1_i32,  1_i32 + shear_factor, -1_i32),
        Point3::new(-1_i32, -1_i32 + shear_factor, -1_i32),
        Point3::new( 1_i32, -1_i32 + shear_factor, -1_i32),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yz_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yz(shear_factor);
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
        Vector3::new( 1_i32,  1_i32 - shear_factor,  1_i32),
        Vector3::new(-1_i32,  1_i32 - shear_factor,  1_i32),
        Vector3::new(-1_i32, -1_i32 - shear_factor,  1_i32),
        Vector3::new( 1_i32, -1_i32 - shear_factor,  1_i32),
        Vector3::new( 1_i32,  1_i32 + shear_factor, -1_i32),
        Vector3::new(-1_i32,  1_i32 + shear_factor, -1_i32),
        Vector3::new(-1_i32, -1_i32 + shear_factor, -1_i32),
        Vector3::new( 1_i32, -1_i32 + shear_factor, -1_i32),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yz_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yz(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32, 0_i32),
        Point3::new(-1_i32,  1_i32, 0_i32),
        Point3::new(-1_i32, -1_i32, 0_i32),
        Point3::new( 1_i32, -1_i32, 0_i32),
        Point3::new( 0_i32,  0_i32, 0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_yz_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_yz(shear_factor);
    let vertices = [
        Vector3::new( 1_i32,  1_i32, 0_i32),
        Vector3::new(-1_i32,  1_i32, 0_i32),
        Vector3::new(-1_i32, -1_i32, 0_i32),
        Vector3::new( 1_i32, -1_i32, 0_i32),
        Vector3::new( 0_i32,  0_i32, 0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zx_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zx(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32, -1_i32, -1_i32),
        Point3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Point3::new( 1_i32,  1_i32,  1_i32 - shear_factor),
        Point3::new(-1_i32,  1_i32,  1_i32 + shear_factor),
        Point3::new(-1_i32, -1_i32,  1_i32 + shear_factor),
        Point3::new( 1_i32, -1_i32,  1_i32 - shear_factor),
        Point3::new( 1_i32,  1_i32, -1_i32 - shear_factor),
        Point3::new(-1_i32,  1_i32, -1_i32 + shear_factor),
        Point3::new(-1_i32, -1_i32, -1_i32 + shear_factor),
        Point3::new( 1_i32, -1_i32, -1_i32 - shear_factor),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zx_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zx(shear_factor);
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
        Vector3::new( 1_i32,  1_i32,  1_i32 - shear_factor),
        Vector3::new(-1_i32,  1_i32,  1_i32 + shear_factor),
        Vector3::new(-1_i32, -1_i32,  1_i32 + shear_factor),
        Vector3::new( 1_i32, -1_i32,  1_i32 - shear_factor),
        Vector3::new( 1_i32,  1_i32, -1_i32 - shear_factor),
        Vector3::new(-1_i32,  1_i32, -1_i32 + shear_factor),
        Vector3::new(-1_i32, -1_i32, -1_i32 + shear_factor),
        Vector3::new( 1_i32, -1_i32, -1_i32 - shear_factor),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zx_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zx(shear_factor);
    let vertices = [
        Point3::new(0_i32,  1_i32,  1_i32),
        Point3::new(0_i32, -1_i32,  1_i32),
        Point3::new(0_i32, -1_i32, -1_i32),
        Point3::new(0_i32,  1_i32, -1_i32),
        Point3::new(0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zx_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zx(shear_factor);
    let vertices = [
        Vector3::new(0_i32,  1_i32,  1_i32),
        Vector3::new(0_i32, -1_i32,  1_i32),
        Vector3::new(0_i32, -1_i32, -1_i32),
        Vector3::new(0_i32,  1_i32, -1_i32),
        Vector3::new(0_i32,  0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zy_inverse_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zy(shear_factor);
    let vertices = [
        Point3::new( 1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32,  1_i32,  1_i32),
        Point3::new(-1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32, -1_i32,  1_i32),
        Point3::new( 1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32,  1_i32, -1_i32),
        Point3::new(-1_i32, -1_i32, -1_i32),
        Point3::new( 1_i32, -1_i32, -1_i32),
    ];
    let expected = [
        Point3::new( 1_i32,  1_i32,  1_i32 - shear_factor),
        Point3::new(-1_i32,  1_i32,  1_i32 - shear_factor),
        Point3::new(-1_i32, -1_i32,  1_i32 + shear_factor),
        Point3::new( 1_i32, -1_i32,  1_i32 + shear_factor),
        Point3::new( 1_i32,  1_i32, -1_i32 - shear_factor),
        Point3::new(-1_i32,  1_i32, -1_i32 - shear_factor),
        Point3::new(-1_i32, -1_i32, -1_i32 + shear_factor),
        Point3::new( 1_i32, -1_i32, -1_i32 + shear_factor),
    ];
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zy_inverse_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zy(shear_factor);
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
        Vector3::new( 1_i32,  1_i32,  1_i32 - shear_factor),
        Vector3::new(-1_i32,  1_i32,  1_i32 - shear_factor),
        Vector3::new(-1_i32, -1_i32,  1_i32 + shear_factor),
        Vector3::new( 1_i32, -1_i32,  1_i32 + shear_factor),
        Vector3::new( 1_i32,  1_i32, -1_i32 - shear_factor),
        Vector3::new(-1_i32,  1_i32, -1_i32 - shear_factor),
        Vector3::new(-1_i32, -1_i32, -1_i32 + shear_factor),
        Vector3::new( 1_i32, -1_i32, -1_i32 + shear_factor),
    ];
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zy_inverse_shearing_plane_point() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zy(shear_factor);
    let vertices = [
        Point3::new( 1_i32, 0_i32,  1_i32),
        Point3::new(-1_i32, 0_i32,  1_i32),
        Point3::new(-1_i32, 0_i32, -1_i32),
        Point3::new( 1_i32, 0_i32, -1_i32),
        Point3::new( 0_i32, 0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_zy_inverse_shearing_plane_vector() {
    let shear_factor = 5_i32;
    let shear = Shear3::from_shear_zy(shear_factor);
    let vertices = [
        Vector3::new( 1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32,  1_i32),
        Vector3::new(-1_i32, 0_i32, -1_i32),
        Vector3::new( 1_i32, 0_i32, -1_i32),
        Vector3::new( 0_i32, 0_i32,  0_i32),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_xy_inverse() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = Shear3::from_shear_xy(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_xz_inverse() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = Shear3::from_shear_xz(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_yx_inverse() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = Shear3::from_shear_yx(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_yz_inverse() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = Shear3::from_shear_yz(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_zx_inverse() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = Shear3::from_shear_zx(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_inverse_from_shear_zy_inverse() {
    let shear_factor = 15_f64;
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = Shear3::from_shear_zy(-shear_factor);
    let result = shear.inverse();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_identity_shear_inverse_point() {
    let shear = Shear3::identity();
    let vertices = [
        Point3::new( 0_f64,  0_f64,  0_f64),
        Point3::new( 0_f64,  1_f64,  0_f64),
        Point3::new( 1_f64,  0_f64,  0_f64),
        Point3::new( 1_f64,  1_f64,  0_f64),
        Point3::new( 0_f64, -1_f64,  0_f64),
        Point3::new(-1_f64,  0_f64,  0_f64),
        Point3::new(-1_f64, -1_f64,  0_f64),
        Point3::new( 1_f64, -1_f64,  0_f64),
        Point3::new(-1_f64,  1_f64,  0_f64),
        Point3::new( 0_f64,  0_f64,  1_f64),
        Point3::new( 0_f64,  1_f64,  1_f64),
        Point3::new( 1_f64,  0_f64,  1_f64),
        Point3::new( 1_f64,  1_f64,  1_f64),
        Point3::new( 0_f64, -1_f64,  1_f64),
        Point3::new(-1_f64,  0_f64,  1_f64),
        Point3::new(-1_f64, -1_f64,  1_f64),
        Point3::new( 1_f64, -1_f64,  1_f64),
        Point3::new(-1_f64,  1_f64,  1_f64),
        Point3::new( 0_f64,  0_f64, -1_f64),
        Point3::new( 0_f64,  1_f64, -1_f64),
        Point3::new( 1_f64,  0_f64, -1_f64),
        Point3::new( 1_f64,  1_f64, -1_f64),
        Point3::new( 0_f64, -1_f64, -1_f64),
        Point3::new(-1_f64,  0_f64, -1_f64),
        Point3::new(-1_f64, -1_f64, -1_f64),
        Point3::new( 1_f64, -1_f64, -1_f64),
        Point3::new(-1_f64,  1_f64, -1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|p| shear.inverse_apply_point(&p));

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_identity_shear_inverse_vector() {
    let shear = Shear3::identity();
    let vertices = [
        Vector3::new( 0_f64,  0_f64,  0_f64),
        Vector3::new( 0_f64,  1_f64,  0_f64),
        Vector3::new( 1_f64,  0_f64,  0_f64),
        Vector3::new( 1_f64,  1_f64,  0_f64),
        Vector3::new( 0_f64, -1_f64,  0_f64),
        Vector3::new(-1_f64,  0_f64,  0_f64),
        Vector3::new(-1_f64, -1_f64,  0_f64),
        Vector3::new( 1_f64, -1_f64,  0_f64),
        Vector3::new(-1_f64,  1_f64,  0_f64),
        Vector3::new( 0_f64,  0_f64,  1_f64),
        Vector3::new( 0_f64,  1_f64,  1_f64),
        Vector3::new( 1_f64,  0_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new( 0_f64, -1_f64,  1_f64),
        Vector3::new(-1_f64,  0_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new( 0_f64,  0_f64, -1_f64),
        Vector3::new( 0_f64,  1_f64, -1_f64),
        Vector3::new( 1_f64,  0_f64, -1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new( 0_f64, -1_f64, -1_f64),
        Vector3::new(-1_f64,  0_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
    ];
    let expected = vertices;
    let result = vertices.map(|v| shear.inverse_apply_vector(&v));

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_xy_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = 4_f64;
    let result = shear.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_xz_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector3::unit_x());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = 4_f64;
    let result = shear.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_yx_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_x());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let expected = 4_f64;
    let result = shear.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_yz_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector3::unit_y());
    let normal = Unit::from_value(Vector3::unit_z());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let shear_inv = shear.inverse();
    let expected = 4_f64;
    let result = shear_inv.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_zx_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let shear_inv = shear.inverse();
    let expected = 4_f64;
    let result = shear_inv.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[test]
fn test_from_shear_zy_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector3::unit_z());
    let normal = Unit::from_value(Vector3::unit_y());
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let shear_inv = shear.inverse();
    let expected = 4_f64;
    let result = shear_inv.to_affine_matrix().trace();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_inverse_trace() {
    let shear_factor = 10_f64;
    let direction = Unit::from_value(Vector3::new(
        -f64::sqrt(4_f64 / 10_f64),
        -f64::sqrt(1_f64 / 10_f64),
         f64::sqrt(5_f64 / 10_f64),
    ));
    let normal = Unit::from_value(Vector3::new(
         f64::sqrt(4_f64 / 10_f64),
         f64::sqrt(1_f64 / 10_f64),
         f64::sqrt(5_f64 / 10_f64),
    ));
    let shear = Shear3::from_shear(shear_factor, &direction, &normal);
    let shear_inv = shear.inverse();
    let expected = 4_f64;
    let result = shear_inv.to_affine_matrix().trace();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
