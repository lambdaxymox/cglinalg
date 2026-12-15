use approx_cmp::assert_relative_eq;
use cglinalg_core::Matrix4x4;
use cglinalg_trigonometry::Degrees;

#[rustfmt::skip]
#[test]
fn test_from_orthographic() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let expected = Matrix4x4::new(
        1_f64 / 4_f64,  0_f64,          0_f64,            0_f64,
        0_f64,          1_f64 / 2_f64,  0_f64,            0_f64,
        0_f64,          0_f64,         -2_f64 / 99_f64,   0_f64,
        0_f64,          0_f64,         -101_f64 / 99_f64, 1_f64,
    );
    let result = Matrix4x4::from_orthographic(left, right, bottom, top, near, far);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_perspective_fov() {
    let vertical_fov = Degrees(72_f32);
    let aspect_ratio = 800_f32 / 600_f32;
    let near = 0.1_f32;
    let far = 100_f32;
    let expected = Matrix4x4::new(
        1.0322863_f32, 0_f32,          0_f32,         0_f32,
        0_f32,         1.3763818_f32,  0_f32,         0_f32,
        0_f32,         0_f32,         -1.002002_f32, -1_f32,
        0_f32,         0_f32,         -0.2002002_f32, 0_f32,
    );
    let result = Matrix4x4::from_perspective_fov(vertical_fov, aspect_ratio, near, far);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f32>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_perspective() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 3_f64;
    let near = 1_f64;
    let far = 100_f64;
    let expected = Matrix4x4::new(
        1_f64 / 4_f64, 0_f64,          0_f64,             0_f64,
        0_f64,         2_f64 / 5_f64,  0_f64,             0_f64,
        0_f64,         1_f64 / 5_f64, -101_f64 / 99_f64, -1_f64,
        0_f64,         0_f64,         -200_f64 / 99_f64,  0_f64,
    );
    let result = Matrix4x4::from_perspective(left, right, bottom, top, near, far);

    assert_eq!(result, expected);
}
