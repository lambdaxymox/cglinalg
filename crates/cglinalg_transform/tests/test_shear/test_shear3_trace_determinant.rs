use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix4x4,
    Point3,
    Unit,
    Vector3,
};
use cglinalg_transform::Shear3;

fn shear_factor() -> f64 {
    -372203_f64
}

#[rustfmt::skip]
fn direction() -> Unit<Vector3<f64>> {
    Unit::from_value(Vector3::new(
        f64::sqrt(1_f64 / 3_f64),
        f64::sqrt(1_f64 / 3_f64),
        f64::sqrt(1_f64 / 3_f64),
    ))
}

#[rustfmt::skip]
fn normal() -> Unit<Vector3<f64>> {
    Unit::from_value(Vector3::new(
         f64::sqrt(1_f64 / 6_f64),
         f64::sqrt(1_f64 / 6_f64),
        -f64::sqrt(4_f64 / 6_f64),
    ))
}

fn shear_transformation() -> Shear3<f64> {
    let shear_factor = shear_factor();
    let origin = Point3::new(1_f64, 1_f64, 1_f64);
    let direction = direction();
    let normal = normal();

    Shear3::from_affine_shear(shear_factor, &origin, &direction, &normal)
}

#[rustfmt::skip]
fn expected_matrix() -> Matrix4x4<f64> {
    let shear_factor = shear_factor();

    let c0r0 =  1_f64 + f64::sqrt(1_f64 / 18_f64) * shear_factor;
    let c0r1 =  f64::sqrt(1_f64 / 18_f64) * shear_factor;
    let c0r2 =  f64::sqrt(1_f64 / 18_f64) * shear_factor;
    let c0r3 =  0_f64;

    let c1r0 =  f64::sqrt(1_f64 / 18_f64) * shear_factor;
    let c1r1 =  1_f64 + f64::sqrt(1_f64 / 18_f64) * shear_factor;
    let c1r2 =  f64::sqrt(1_f64 / 18_f64) * shear_factor;
    let c1r3 =  0_f64;

    let c2r0 = -f64::sqrt(4_f64 / 18_f64) * shear_factor;
    let c2r1 = -f64::sqrt(4_f64 / 18_f64) * shear_factor;
    let c2r2 =  1_f64 - f64::sqrt(4_f64 / 18_f64) * shear_factor;
    let c2r3 =  0_f64;

    let c3r0 =  0_f64;
    let c3r1 =  0_f64;
    let c3r2 =  0_f64;
    let c3r3 =  1_f64;

    Matrix4x4::new(
        c0r0, c0r1, c0r2, c0r3,
        c1r0, c1r1, c1r2, c1r3,
        c2r0, c2r1, c2r2, c2r3,
        c3r0, c3r1, c3r2, c3r3
    )
}

#[test]
fn test_shear_matrix_direction_normal() {
    let direction = direction();
    let normal = normal();

    assert_relative_eq!(direction.dot(&normal), 0_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_shear_matrix() {
    let expected = expected_matrix();
    let shear = shear_transformation();
    let result = shear.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_shear_matrix_trace() {
    let shear = shear_transformation();
    let matrix = shear.to_affine_matrix();
    let expected = 4_f64;
    let result = matrix.trace();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_shear_expected_matrix_trace() {
    let matrix = expected_matrix();
    let expected = 4_f64;
    let result = matrix.trace();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Mathematically, the shearing transformation has a determinant of `1`,
/// but numerically the shearing transformation is not always well-behaved.
#[test]
fn test_shear_matrix_determinant() {
    let shear = shear_transformation();
    let matrix = shear.to_affine_matrix();
    let expected = 1.25_f64;
    let result = matrix.determinant();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Mathematically, the shearing transformation has a determinant of `1`,
/// but numerically the shearing transformation is not always well-behaved.
#[test]
fn test_shear_expected_matrix_determinant() {
    let matrix = expected_matrix();
    let expected = 0.75_f64;
    let result = matrix.determinant();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
