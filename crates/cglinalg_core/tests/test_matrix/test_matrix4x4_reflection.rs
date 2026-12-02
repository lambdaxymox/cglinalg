use cglinalg_core::{
    Matrix4x4,
    Point3,
    Unit,
    Vector3,
    Vector4,
};

#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_xy_plane() {
    let bias = Point3::origin();
    let normal = Unit::from_value(Vector3::unit_z());
    let expected = Matrix4x4::new(
        1_f64, 0_f64,  0_f64, 0_f64,
        0_f64, 1_f64,  0_f64, 0_f64,
        0_f64, 0_f64, -1_f64, 0_f64,
        0_f64, 0_f64,  0_f64, 1_f64,
    );
    let result = Matrix4x4::from_affine_reflection(&normal, &bias);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_zx_plane() {
    let bias = Point3::origin();
    let normal = Unit::from_value(-Vector3::unit_y());
    let expected = Matrix4x4::new(
        1_f64,  0_f64, 0_f64, 0_f64,
        0_f64, -1_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 1_f64, 0_f64,
        0_f64,  0_f64, 0_f64, 1_f64,
    );
    let result = Matrix4x4::from_affine_reflection(&normal, &bias);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_yz_plane() {
    let bias = Point3::origin();
    let normal = Unit::from_value(Vector3::unit_x());
    let expected = Matrix4x4::new(
        -1_f64,  0_f64, 0_f64,  0_f64,
         0_f64,  1_f64, 0_f64,  0_f64,
         0_f64,  0_f64, 1_f64,  0_f64,
         0_f64,  0_f64, 0_f64,  1_f64,
    );
    let result = Matrix4x4::from_affine_reflection(&normal, &bias);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_reflection_plane1() {
    // The plane `z = 1`.
    let bias = Point3::new(0_f64, 0_f64, 1_f64);
    let normal = Unit::from_value(Vector3::new(0_f64, 0_f64, 1_f64));
    let matrix = Matrix4x4::from_affine_reflection(&normal, &bias);
    let vector = Vector4::new(1_f64, 1_f64, 0.5_f64, 1_f64);
    let expected = Vector4::new(1_f64, 1_f64, 1.5_f64, 1_f64);
    let result = matrix * vector;

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_reflection_plane2() {
    // The plane `x = -1`.
    let bias = Point3::new(-1_f64, 0_f64, 0_f64);
    let normal = Unit::from_value(Vector3::new(1_f64, 0_f64, 0_f64));
    let matrix = Matrix4x4::from_affine_reflection(&normal, &bias);
    let vector = Vector4::new(-2_f64, 1_f64, 1_f64, 1_f64);
    let expected = Vector4::new(0_f64, 1_f64, 1_f64, 1_f64);
    let result = matrix * vector;

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_reflection_plane3() {
    // The plane `y = 1`.
    let bias = Point3::new(0_f64, 1_f64, 0_f64);
    let normal = Unit::from_value(Vector3::new(0_f64, 1_f64, 0_f64));
    let matrix = Matrix4x4::from_affine_reflection(&normal, &bias);
    let vector = Vector4::new(0_f64, 0_f64, 0_f64, 1_f64);
    let expected = Vector4::new(0_f64, 2_f64, 0_f64, 1_f64);
    let result = matrix * vector;

    assert_eq!(result, expected);
}
