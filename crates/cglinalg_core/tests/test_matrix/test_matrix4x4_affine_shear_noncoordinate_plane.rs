//! Shearing along the plane `(1 / 2) * x + (1 / 3) * y - z + 1 == 0`
//! with origin `[2, 3, 3]`, direction `[2 / sqrt(17), 3 / sqrt(17), 2 / sqrt(17)]`,
//! and normal `[0, -2 / sqrt(13), 3 / sqrt(13)]`.
use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix4x4,
    Point3,
    Unit,
    Vector3,
    Vector4,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

fn shear_factor() -> f64 {
    11_f64
}

fn origin() -> Point3<f64> {
    Point3::new(2_f64, 3_f64, 3_f64)
}

#[rustfmt::skip]
fn direction() -> Unit<Vector3<f64>> {
    Unit::from_value(Vector3::new(
        2_f64 / f64::sqrt(17_f64),
        3_f64 / f64::sqrt(17_f64),
        2_f64 / f64::sqrt(17_f64),
    ))
}

#[rustfmt::skip]
fn normal() -> Unit<Vector3<f64>> {
    Unit::from_value(Vector3::new(
         0_f64,
        -2_f64 / f64::sqrt(13_f64),
         3_f64 / f64::sqrt(13_f64),
    ))
}

fn rotation_angle_x_yz() -> Radians<f64> {
    Radians(f64::atan2(2_f64 / 3_f64, 1_f64))
}

fn rotation_angle_z_xy() -> Radians<f64> {
    Radians(f64::atan2(13_f64 / (2_f64 * f64::sqrt(13_f64)), 1_f64))
}

fn translation() -> Matrix4x4<f64> {
    Matrix4x4::from_affine_translation(&Vector3::new(0_f64, 0_f64, 1_f64))
}

fn translation_inv() -> Matrix4x4<f64> {
    Matrix4x4::from_affine_translation(&Vector3::new(0_f64, 0_f64, -1_f64))
}

#[rustfmt::skip]
fn rotation_x_yz() -> Matrix4x4<f64> {
    Matrix4x4::new(
        1_f64,  0_f64,                     0_f64,                     0_f64,
        0_f64,  f64::sqrt(9_f64 / 13_f64), f64::sqrt(4_f64 / 13_f64), 0_f64,
        0_f64, -f64::sqrt(4_f64 / 13_f64), f64::sqrt(9_f64 / 13_f64), 0_f64,
        0_f64,  0_f64,                     0_f64,                     1_f64,
    )
}

#[rustfmt::skip]
fn rotation_x_yz_inv() -> Matrix4x4<f64> {
    Matrix4x4::new(
        1_f64, 0_f64,                      0_f64,                     0_f64,
        0_f64, f64::sqrt(9_f64 / 13_f64), -f64::sqrt(4_f64 / 13_f64), 0_f64,
        0_f64, f64::sqrt(4_f64 / 13_f64),  f64::sqrt(9_f64 / 13_f64), 0_f64,
        0_f64, 0_f64,                      0_f64,                     1_f64,
    )
}

#[rustfmt::skip]
fn rotation_z_xy() -> Matrix4x4<f64> {
    Matrix4x4::new(
         f64::sqrt(4_f64 / 17_f64),  f64::sqrt(13_f64 / 17_f64), 0_f64, 0_f64,
        -f64::sqrt(13_f64 / 17_f64), f64::sqrt(4_f64 / 17_f64),  0_f64, 0_f64,
         0_f64,                      0_f64,                      1_f64, 0_f64,
         0_f64,                      0_f64,                      0_f64, 1_f64,
    )
}

#[rustfmt::skip]
fn rotation_z_xy_inv() -> Matrix4x4<f64> {
    Matrix4x4::new(
        f64::sqrt(4_f64 / 17_f64),  -f64::sqrt(13_f64 / 17_f64), 0_f64, 0_f64,
        f64::sqrt(13_f64 / 17_f64),  f64::sqrt(4_f64 / 17_f64),  0_f64, 0_f64,
        0_f64,                       0_f64,                      1_f64, 0_f64,
        0_f64,                       0_f64,                      0_f64, 1_f64,
    )
}

#[rustfmt::skip]
fn rotation() -> Matrix4x4<f64> {
    let c0r0 =  f64::sqrt(4_f64 / 17_f64);
    let c0r1 =  f64::sqrt(9_f64 / 17_f64);
    let c0r2 =  f64::sqrt(4_f64 / 17_f64);
    let c0r3 =  0_f64;

    let c1r0 = -f64::sqrt(13_f64 / 17_f64);
    let c1r1 =  6_f64 / f64::sqrt(221_f64);
    let c1r2 =  4_f64 / f64::sqrt(221_f64);
    let c1r3 =  0_f64;

    let c2r0 =  0_f64;
    let c2r1 = -f64::sqrt(4_f64 / 13_f64);
    let c2r2 =  f64::sqrt(9_f64 / 13_f64);
    let c2r3 =  0_f64;

    let c3r0 =  0_f64;
    let c3r1 =  0_f64;
    let c3r2 =  0_f64;
    let c3r3 =  1_f64;

    Matrix4x4::new(
        c0r0, c0r1, c0r2, c0r3,
        c1r0, c1r1, c1r2, c1r3,
        c2r0, c2r1, c2r2, c2r3,
        c3r0, c3r1, c3r2, c3r3,
    )
}

#[rustfmt::skip]
fn rotation_inv() -> Matrix4x4<f64> {
    let c0r0 =  f64::sqrt(4_f64 / 17_f64);
    let c0r1 = -f64::sqrt(13_f64 / 17_f64);
    let c0r2 =  0_f64;
    let c0r3 =  0_f64;

    let c1r0 =  f64::sqrt(9_f64 / 17_f64);
    let c1r1 =  6_f64 / f64::sqrt(221_f64);
    let c1r2 = -f64::sqrt(4_f64 / 13_f64);
    let c1r3 =  0_f64;

    let c2r0 =  f64::sqrt(4_f64 / 17_f64);
    let c2r1 =  4_f64 / f64::sqrt(221_f64);
    let c2r2 =  f64::sqrt(9_f64 / 13_f64);
    let c2r3 =  0_f64;

    let c3r0 =  0_f64;
    let c3r1 =  0_f64;
    let c3r2 =  0_f64;
    let c3r3 =  1_f64;

    Matrix4x4::new(
        c0r0, c0r1, c0r2, c0r3,
        c1r0, c1r1, c1r2, c1r3,
        c2r0, c2r1, c2r2, c2r3,
        c3r0, c3r1, c3r2, c3r3,
    )
}

#[rustfmt::skip]
fn shear_matrix_xz() -> Matrix4x4<f64> {
    let shear_factor = shear_factor();

    Matrix4x4::new(
        1_f64,        0_f64, 0_f64, 0_f64,
        0_f64,        1_f64, 0_f64, 0_f64,
        shear_factor, 0_f64, 1_f64, 0_f64,
        0_f64,        0_f64, 0_f64, 1_f64,
    )
}

#[test]
fn test_rotation_angle_x_yz() {
    let rotation_angle_x_yz = rotation_angle_x_yz();

    assert_relative_eq!(
        rotation_angle_x_yz.cos(),
        3_f64 / f64::sqrt(13_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
    assert_relative_eq!(
        rotation_angle_x_yz.sin(),
        2_f64 / f64::sqrt(13_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_rotation_angle_z_xy() {
    let rotation_angle_z_xy = rotation_angle_z_xy();

    assert_relative_eq!(
        rotation_angle_z_xy.cos(),
        f64::sqrt(4_f64 / 17_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
    assert_relative_eq!(
        rotation_angle_z_xy.sin(),
        f64::sqrt(13_f64 / 17_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_from_affine_shear_translation_inv() {
    let translation = translation();
    let expected = translation_inv();
    let result = translation.try_inverse().unwrap();

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_shear_rotation_x_yz() {
    let rotation_angle_x_yz = rotation_angle_x_yz();
    let expected = rotation_x_yz();
    let result = Matrix4x4::from_affine_angle_x(rotation_angle_x_yz);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_rotation_x_yz_inv() {
    let rotation_angle_x_yz = rotation_angle_x_yz();
    let expected = rotation_x_yz_inv();
    let result = Matrix4x4::from_affine_angle_x(-rotation_angle_x_yz);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_rotation_z_xy() {
    let rotation_angle_z_xy = rotation_angle_z_xy();
    let expected = rotation_z_xy();
    let result = Matrix4x4::from_affine_angle_z(rotation_angle_z_xy);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_rotation_z_xy_inv() {
    let rotation_angle_z_xy = rotation_angle_z_xy();
    let expected = rotation_z_xy_inv();
    let result = Matrix4x4::from_affine_angle_z(-rotation_angle_z_xy);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_rotation() {
    let expected = rotation();
    let rotation_x_yz = rotation_x_yz();
    let rotation_z_xy = rotation_z_xy();
    let result = rotation_x_yz * rotation_z_xy;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_rotation_inv() {
    let expected = rotation_inv();
    let rotation = rotation();
    let result = rotation.try_inverse().unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_origin_xz() {
    let translation = translation();
    let rotation = rotation();
    let origin = origin();
    let origin_xz = Vector4::new(f64::sqrt(17_f64), 0_f64, 0_f64, 1_f64);
    let expected = origin;
    let result = {
        let _origin = origin.to_vector().extend(1_f64);
        let _origin_xz = translation * rotation * origin_xz;
        Point3::new(_origin_xz[0], _origin_xz[1], _origin_xz[2])
    };

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_direction_xz() {
    let direction = direction();
    let rotation_inv = rotation_inv();
    let expected = Vector4::unit_x();
    let result = {
        let _direction = direction.into_inner().extend(0_f64);
        rotation_inv * _direction
    };

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_normal_xz() {
    let normal = normal();
    let rotation_inv = rotation_inv();
    let expected = Vector4::unit_z();
    let result = {
        let _normal = normal.into_inner().extend(0_f64);
        rotation_inv * _normal
    };

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_coordinates_vertices() {
    let vertices = [
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
    ];
    let translation = translation();
    let rotation = rotation();
    let vertices_xz = [
        Vector4::new( 1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64,  1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64,  1_f64, 1_f64),
        Vector4::new( 1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64,  1_f64, -1_f64, 1_f64),
        Vector4::new(-1_f64, -1_f64, -1_f64, 1_f64),
        Vector4::new( 1_f64, -1_f64, -1_f64, 1_f64),
    ];
    let result = vertices_xz.map(|v| translation * rotation * v);

    assert_relative_eq!(result, vertices, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_vertices() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vertices = [
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
            -f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
             f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) + 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) + 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  - f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  - f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64),
             f64::sqrt(4_f64 / 13_f64)  + f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64),
            -f64::sqrt(9_f64 / 13_f64)  + f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64,
             1_f64,
        ),
    ];
    let expected = [
        Vector4::new(
             f64::sqrt(4_f64 / 17_f64) - f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64) * shear_factor,
            -f64::sqrt(4_f64 / 13_f64) + f64::sqrt(9_f64 / 17_f64)  + 6_f64 / f64::sqrt(221_f64) + f64::sqrt(9_f64 / 17_f64) * shear_factor,
             f64::sqrt(9_f64 / 13_f64) + f64::sqrt(4_f64 / 17_f64)  + 4_f64 / f64::sqrt(221_f64) + 1_f64 + f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(4_f64 / 17_f64) - f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64) * shear_factor,
            -f64::sqrt(4_f64 / 13_f64) - f64::sqrt(9_f64 / 17_f64)  + 6_f64 / f64::sqrt(221_f64) + f64::sqrt(9_f64 / 17_f64) * shear_factor,
             f64::sqrt(9_f64 / 13_f64) - f64::sqrt(4_f64 / 17_f64)  + 4_f64 / f64::sqrt(221_f64) + 1_f64 + f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(4_f64 / 17_f64) + f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64) * shear_factor,
            -f64::sqrt(4_f64 / 13_f64) - f64::sqrt(9_f64 / 17_f64)  - 6_f64 / f64::sqrt(221_f64) + f64::sqrt(9_f64 / 17_f64) * shear_factor,
             f64::sqrt(9_f64 / 13_f64) - f64::sqrt(4_f64 / 17_f64)  - 4_f64 / f64::sqrt(221_f64) + 1_f64 + f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(4_f64 / 17_f64) + f64::sqrt(13_f64 / 17_f64) + f64::sqrt(4_f64 / 17_f64) * shear_factor,
            -f64::sqrt(4_f64 / 13_f64) + f64::sqrt(9_f64 / 17_f64)  - 6_f64 / f64::sqrt(221_f64) + f64::sqrt(9_f64 / 17_f64) * shear_factor,
             f64::sqrt(9_f64 / 13_f64) + f64::sqrt(4_f64 / 17_f64)  - 4_f64 / f64::sqrt(221_f64) + 1_f64 + f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(4_f64 / 17_f64) - f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             f64::sqrt(4_f64 / 13_f64) + f64::sqrt(9_f64 / 17_f64)  + 6_f64 / f64::sqrt(221_f64) - f64::sqrt(9_f64 / 17_f64) * shear_factor,
            -f64::sqrt(9_f64 / 13_f64) + f64::sqrt(4_f64 / 17_f64)  + 4_f64 / f64::sqrt(221_f64) + 1_f64 - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(4_f64 / 17_f64) - f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             f64::sqrt(4_f64 / 13_f64) - f64::sqrt(9_f64 / 17_f64)  + 6_f64 / f64::sqrt(221_f64) - f64::sqrt(9_f64 / 17_f64) * shear_factor,
            -f64::sqrt(9_f64 / 13_f64) - f64::sqrt(4_f64 / 17_f64)  + 4_f64 / f64::sqrt(221_f64) + 1_f64 - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
        Vector4::new(
            -f64::sqrt(4_f64 / 17_f64) + f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             f64::sqrt(4_f64 / 13_f64) - f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64) - f64::sqrt(9_f64 / 17_f64) * shear_factor,
            -f64::sqrt(9_f64 / 13_f64) - f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64 - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
        Vector4::new(
             f64::sqrt(4_f64 / 17_f64) + f64::sqrt(13_f64 / 17_f64) - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             f64::sqrt(4_f64 / 13_f64) + f64::sqrt(9_f64 / 17_f64) - 6_f64 / f64::sqrt(221_f64) - f64::sqrt(9_f64 / 17_f64) * shear_factor,
            -f64::sqrt(9_f64 / 13_f64) + f64::sqrt(4_f64 / 17_f64) - 4_f64 / f64::sqrt(221_f64) + 1_f64 - f64::sqrt(4_f64 / 17_f64) * shear_factor,
             1_f64,
        ),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_shear_matrix() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let expected = {
        let c0r0 = 1_f64;
        let c0r1 = 0_f64;
        let c0r2 = 0_f64;
        let c0r3 = 0_f64;

        let c1r0 = (-4_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c1r1 = 1_f64 - (6_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c1r2 = (-4_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c1r3 = 0_f64;

        let c2r0 = (6_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c2r1 = (9_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c2r2 = 1_f64 + (6_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c2r3 = 0_f64;

        let c3r0 = (-6_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c3r1 = (-9_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c3r2 = (-6_f64 / f64::sqrt(221_f64)) * shear_factor;
        let c3r3 = 1_f64;

        Matrix4x4::new(
            c0r0, c0r1, c0r2, c0r3,
            c1r0, c1r1, c1r2, c1r3,
            c2r0, c2r1, c2r2, c2r3,
            c3r0, c3r1, c3r2, c3r3,
        )
    };
    let result = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_matrix_alternative_path() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let translation = translation();
    let translation_inv = translation_inv();
    let rotation = rotation();
    let rotation_inv = rotation_inv();
    let shear_matrix_xz = shear_matrix_xz();
    let expected = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let result = (translation * rotation) * shear_matrix_xz * (rotation_inv * translation_inv);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_shear_does_not_change_homogeneous_coordinate() {
    let shear_factor = shear_factor();
    let origin = origin();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix4x4::from_affine_shear(shear_factor, &origin, &direction, &normal);
    let vector_in_plane = Vector4::new(0_f64, 0_f64, 1_f64, 1_f64);
    let expected = vector_in_plane;
    let result = matrix * vector_in_plane;

    assert_eq!(result[3], expected[3]);
}
