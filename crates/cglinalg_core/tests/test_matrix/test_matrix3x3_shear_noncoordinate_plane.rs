//! Shearing along the plane `(1 / sqrt(3)) * x + (1 / sqrt(3)) * y - z == 0`
//! with direction `[sqrt(3 / 10), sqrt(3 / 10), sqrt(4 / 10)]` and normal
//! `[-sqrt(2 / 10), -sqrt(2 / 10), sqrt(6 / 10)]`.
use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix3x3,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

fn shear_factor() -> f64 {
    15_f64
}

fn rotation_angle_z_xy() -> Radians<f64> {
    let tan_rotation_angle_z_xy = 1_f64;

    Radians::atan2(tan_rotation_angle_z_xy, 1_f64)
}

fn rotation_angle_y_zx() -> Radians<f64> {
    let tan_rotation_y_zx = -f64::sqrt(2_f64 / 3_f64);

    Radians::atan2(tan_rotation_y_zx, 1_f64)
}

#[rustfmt::skip]
fn direction() -> Unit<Vector3<f64>> {
    Unit::from_value(Vector3::new(
        f64::sqrt(3_f64 / 10_f64),
        f64::sqrt(3_f64 / 10_f64),
        f64::sqrt(4_f64 / 10_f64),
    ))
}

#[rustfmt::skip]
fn normal() -> Unit<Vector3<f64>> {
    Unit::from_value(Vector3::new(
        -f64::sqrt(2_f64 / 10_f64),
        -f64::sqrt(2_f64 / 10_f64),
         f64::sqrt(6_f64 / 10_f64),
    ))
}

#[rustfmt::skip]
fn rotation_z_xy() -> Matrix3x3<f64> {
    Matrix3x3::new(
         1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    0_f64,                    1_f64,
    )
}

#[rustfmt::skip]
fn rotation_z_xy_inv() -> Matrix3x3<f64> {
    Matrix3x3::new(
        1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64,
        1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                     0_f64,                    1_f64,
    )
}

#[rustfmt::skip]
fn rotation_y_zx() -> Matrix3x3<f64> {
    Matrix3x3::new(
         f64::sqrt(3_f64 / 5_f64), 0_f64, f64::sqrt(2_f64 / 5_f64),
         0_f64,                    1_f64, 0_f64,
        -f64::sqrt(2_f64 / 5_f64), 0_f64, f64::sqrt(3_f64 / 5_f64),
    )
}

#[rustfmt::skip]
fn rotation_y_zx_inv() -> Matrix3x3<f64> {
    Matrix3x3::new(
        f64::sqrt(3_f64 / 5_f64), 0_f64, -f64::sqrt(2_f64 / 5_f64),
        0_f64,                    1_f64,  0_f64,
        f64::sqrt(2_f64 / 5_f64), 0_f64,  f64::sqrt(3_f64 / 5_f64),
    )
}

#[rustfmt::skip]
fn rotation() -> Matrix3x3<f64> {
    Matrix3x3::new(
         f64::sqrt(3_f64 / 10_f64),  f64::sqrt(3_f64 / 10_f64), f64::sqrt(2_f64 / 5_f64),
        -1_f64 / f64::sqrt(2_f64),   1_f64 / f64::sqrt(2_f64),  0_f64,
        -1_f64 / f64::sqrt(5_f64),  -1_f64 / f64::sqrt(5_f64),  f64::sqrt(3_f64 / 5_f64),

    )
}

#[rustfmt::skip]
fn rotation_inv() -> Matrix3x3<f64> {
    Matrix3x3::new(
        f64::sqrt(3_f64 / 10_f64), -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(5_f64),
        f64::sqrt(3_f64/ 10_f64),   1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(5_f64),
        f64::sqrt(2_f64 / 5_f64),   0_f64,                     f64::sqrt(3_f64 / 5_f64),
    )
}

#[rustfmt::skip]
fn shear_matrix_xz() -> Matrix3x3<f64> {
    let shear_factor = shear_factor();

    Matrix3x3::new(
        1_f64,        0_f64, 0_f64,
        0_f64,        1_f64, 0_f64,
        shear_factor, 0_f64, 1_f64,
    )
}

#[test]
fn test_from_shear_rotation_angle_z_xy() {
    let tan_rotation_angle_z_xy = 1_f64;
    let rotation_angle_z_xy = Radians::atan2(tan_rotation_angle_z_xy, 1_f64);

    assert_relative_eq!(
        rotation_angle_z_xy.cos(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
    assert_relative_eq!(
        rotation_angle_z_xy.sin(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_from_shear_rotation_angle_y_zx() {
    let tan_rotation_y_zx = -f64::sqrt(2_f64 / 3_f64);
    let rotation_angle_y_zx = Radians::atan2(tan_rotation_y_zx, 1_f64);

    assert_relative_eq!(
        rotation_angle_y_zx.cos(),
        f64::sqrt(3_f64 / 5_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
    assert_relative_eq!(
        rotation_angle_y_zx.sin(),
        -f64::sqrt(2_f64 / 5_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON
    );
}

#[test]
fn test_from_shear_rotation_z_xy() {
    let rotation_angle_z_xy = rotation_angle_z_xy();
    let expected = rotation_z_xy();
    let result = Matrix3x3::from_angle_z(rotation_angle_z_xy);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_rotation_z_xy_inv() {
    let rotation_angle_z_xy = rotation_angle_z_xy();
    let expected = rotation_z_xy_inv();
    let result_inv = Matrix3x3::from_angle_z(rotation_angle_z_xy);
    let result = result_inv.try_inverse().unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_rotation_y_zx() {
    let rotation_angle_y_zx = rotation_angle_y_zx();
    let expected = rotation_y_zx();
    let result = Matrix3x3::from_angle_y(rotation_angle_y_zx);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_rotation_y_zx_inv() {
    let rotation_angle_y_zx = rotation_angle_y_zx();
    let expected = rotation_y_zx_inv();
    let result_inv = Matrix3x3::from_angle_y(rotation_angle_y_zx);
    let result = result_inv.try_inverse().unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_rotation() {
    let rotation_z_xy = rotation_z_xy();
    let rotation_y_zx = rotation_y_zx();
    let expected = rotation();
    let result = rotation_z_xy * rotation_y_zx;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_rotation_inv() {
    let rotation_z_xy_inv = rotation_z_xy_inv();
    let rotation_y_zx_inv = rotation_y_zx_inv();
    let expected = rotation_inv();
    let result = rotation_y_zx_inv * rotation_z_xy_inv;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_direction_xz() {
    let direction = direction();
    let rotation_inv = rotation_inv();
    let expected = Vector3::unit_x();
    let result = rotation_inv * direction.into_inner();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_normal_xz() {
    let normal = normal();
    let rotation_inv = rotation_inv();
    let expected = Vector3::unit_z();
    let result = rotation_inv * normal.into_inner();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_vertices_xz() {
    let rotation = rotation();
    let vertices = [
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  + f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 5_f64)  - f64::sqrt(2_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 5_f64)  - f64::sqrt(2_f64 / 5_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  + f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
    ];
    let rotated_vertices = [
        Vector3::new( 1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64,  1_f64,  1_f64),
        Vector3::new(-1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64, -1_f64,  1_f64),
        Vector3::new( 1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64,  1_f64, -1_f64),
        Vector3::new(-1_f64, -1_f64, -1_f64),
        Vector3::new( 1_f64, -1_f64, -1_f64),
    ];
    let expected = vertices;
    let result = rotated_vertices.map(|v| rotation * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_vertices() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix3x3::from_shear(shear_factor, &direction, &normal);
    let vertices = [
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  + f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 5_f64)  - f64::sqrt(2_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 5_f64)  - f64::sqrt(2_f64 / 5_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  + f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64)
        ),
    ];
    let expected = [
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(2_f64 / 5_f64)  + f64::sqrt(3_f64 / 5_f64) + f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(3_f64 / 5_f64)  - f64::sqrt(2_f64 / 5_f64) + f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(3_f64 / 5_f64)  - f64::sqrt(2_f64 / 5_f64) + f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64) + f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(2_f64 / 5_f64)  + f64::sqrt(3_f64 / 5_f64) + f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64) - f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
            -f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64) - f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
            -f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64) - f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64) - f64::sqrt(3_f64 / 10_f64) * shear_factor,
             f64::sqrt(2_f64 / 5_f64)  - f64::sqrt(3_f64 / 5_f64) - f64::sqrt(2_f64 / 5_f64) * shear_factor
        ),
    ];
    let result = vertices.map(|v| matrix * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_matrix() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let expected = {
        let c0r0 =  1_f64 - (1_f64 / 5_f64) * f64::sqrt(3_f64 / 2_f64) * shear_factor;
        let c0r1 = -(1_f64 / 5_f64) * f64::sqrt(3_f64 / 2_f64) * shear_factor;
        let c0r2 = -(f64::sqrt(2_f64) / 5_f64) * shear_factor;

        let c1r0 = -(1_f64 / 5_f64) * f64::sqrt(3_f64 / 2_f64) * shear_factor;
        let c1r1 =  1_f64 - (1_f64 / 5_f64) * f64::sqrt(3_f64 / 2_f64) * shear_factor;
        let c1r2 = -(f64::sqrt(2_f64) / 5_f64) * shear_factor;

        let c2r0 =  (3_f64 / (5_f64 * f64::sqrt(2_f64))) * shear_factor;
        let c2r1 =  (3_f64 / (5_f64 * f64::sqrt(2_f64))) * shear_factor;
        let c2r2 =  1_f64 + (f64::sqrt(6_f64) / 5_f64) * shear_factor;

        Matrix3x3::new(
            c0r0, c0r1, c0r2,
            c1r0, c1r1, c1r2,
            c2r0, c2r1, c2r2,
        )
    };
    let result = Matrix3x3::from_shear(shear_factor, &direction, &normal);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_shear_matrix_alternative_path() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let rotation = rotation();
    let rotation_inv = rotation_inv();
    let shear_matrix_xz = shear_matrix_xz();
    let expected = Matrix3x3::from_shear(shear_factor, &direction, &normal);
    let result = rotation * shear_matrix_xz * rotation_inv;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_shear_shearing_plane() {
    let shear_factor = shear_factor();
    let direction = direction();
    let normal = normal();
    let matrix = Matrix3x3::from_shear(shear_factor, &direction, &normal);
    let vertices = [
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  - 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  - 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  - 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) - 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  - 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  + 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  + 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
            -f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
            -f64::sqrt(2_f64 / 5_f64)  + 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
             f64::sqrt(3_f64 / 10_f64) + 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(3_f64 / 10_f64) - 1_f64 / f64::sqrt(2_f64) + 1_f64 / f64::sqrt(5_f64),
             f64::sqrt(2_f64 / 5_f64)  + 2_f64 / f64::sqrt(15_f64)
        ),
        Vector3::new(
             0_f64,
             0_f64,
             0_f64
        ),
    ];
    let expected = vertices;
    let result = vertices.map(|v| matrix * v);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
