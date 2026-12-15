use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix4x4,
    Point3,
    Vector3,
};
use cglinalg_transform::{
    Orthographic3,
    Perspective3,
};
use cglinalg_trigonometry::Degrees;

#[rustfmt::skip]
#[test]
fn test_perspective_projection_matrix() {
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

#[rustfmt::skip]
#[test]
fn test_perspective_projection_transformation() {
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
    let perspective = Perspective3::new(left, right, bottom, top, near, far);
    let result = perspective.matrix();

    assert_eq!(result, &expected);
}

#[rustfmt::skip]
#[test]
fn test_perspective_projection_rectangular_parameters() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 3_f64;
    let near = 1_f64;
    let far = 100_f64;
    let perspective = Perspective3::new(left, right, bottom, top, near, far);

    assert_relative_eq!(perspective.left(),   left,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.right(),  right,  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.bottom(), bottom, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.top(),    top,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.near(),   near,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.far(),    far,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_perspective_projection_fov_matrix() {
    let vertical_fov = Degrees(72_f64);
    let aspect_ratio = 800_f64 / 600_f64;
    let near = 0.1_f64;
    let far = 100_f64;
    let tan_vertical_fov_over_two = f64::sqrt(5_f64 - 2_f64 * f64::sqrt(5_f64));
    let c0r0 = 3_f64 / (4_f64 * tan_vertical_fov_over_two);
    let c1r1 = 1_f64 / tan_vertical_fov_over_two;
    let c2r2 = -100.1_f64 / 99.9_f64;
    let c3r2 = -2_f64 * (100_f64 * (1_f64 / 10_f64)) / (100_f64 - (1_f64 / 10_f64));
    let expected = Matrix4x4::new(
        c0r0,  0_f64, 0_f64,  0_f64,
        0_f64, c1r1,  0_f64,  0_f64,
        0_f64, 0_f64, c2r2,  -1_f64,
        0_f64, 0_f64, c3r2,   0_f64,
    );
    let result = Matrix4x4::from_perspective_fov(vertical_fov, aspect_ratio, near, far);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_perspective_projection_fov_transformation() {
    let vertical_fov = Degrees(72_f64);
    let aspect_ratio = 800_f64 / 600_f64;
    let near = 0.1_f64;
    let far = 100_f64;
    let tan_vertical_fov_over_two = f64::sqrt(5_f64 - 2_f64 * f64::sqrt(5_f64));
    let c0r0 = 3_f64 / (4_f64 * tan_vertical_fov_over_two);
    let c1r1 = 1_f64 / tan_vertical_fov_over_two;
    let c2r2 = -100.1_f64 / 99.9_f64;
    let c3r2 = -2_f64 * (100_f64 * (1_f64 / 10_f64)) / (100_f64 - (1_f64 / 10_f64));
    let expected = Matrix4x4::new(
        c0r0,  0_f64, 0_f64,  0_f64,
        0_f64, c1r1,  0_f64,  0_f64,
        0_f64, 0_f64, c2r2,  -1_f64,
        0_f64, 0_f64, c3r2,   0_f64,
    );
    let perspective = Perspective3::from_vertical_fov(vertical_fov, aspect_ratio, near, far);
    let result = perspective.matrix();

    assert_relative_eq!(result, &expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_perspective_projection_fov_rectangular_parameters() {
    let vertical_fov = Degrees(72_f64);
    let aspect_ratio = 800_f64 / 600_f64;
    let near = 0.1_f64;
    let far = 100_f64;
    let perspective = Perspective3::from_vertical_fov(vertical_fov, aspect_ratio, near, far);
    let expected_left =  (1_f64 / 10_f64) * (4_f64 / 3_f64) * f64::sqrt(5_f64 - 2_f64 * f64::sqrt(5_f64));
    let expected_right = (1_f64 / 10_f64) * (4_f64 / 3_f64) * f64::sqrt(5_f64 - 2_f64 * f64::sqrt(5_f64));
    let expected_bottom = (1_f64 / 10_f64) * (f64::sqrt(5_f64 - 2_f64 * f64::sqrt(5_f64)));
    let expected_top = (1_f64 / 10_f64) * (f64::sqrt(5_f64 - 2_f64 * f64::sqrt(5_f64)));

    assert_relative_eq!(perspective.left(),   expected_left,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.right(),  expected_right,  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.bottom(), expected_bottom, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.top(),    expected_top,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.near(),   near,            abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.far(),    far,             abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_perspective_projection_fov_fov_parameters() {
    let vertical_fov = Degrees(72_f64);
    let aspect_ratio = 800_f64 / 600_f64;
    let near = 0.1_f64;
    let far = 100_f64;
    let perspective = Perspective3::from_vertical_fov(vertical_fov, aspect_ratio, near, far);
    let expected_vertical_fov = vertical_fov.into();

    assert_relative_eq!(perspective.vertical_fov(), expected_vertical_fov, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.aspect_ratio(), aspect_ratio,          abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.near(),         near,                  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(perspective.far(),          far,                   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_perspective_projection_fov_unproject_point() {
    let vertical_fov = Degrees(72_f64);
    let aspect_ratio = 800_f64 / 600_f64;
    let near = 0.1_f64;
    let far = 100_f64;
    let point = Point3::new(-2_f64, 2_f64, -50_f64);
    let projection = Perspective3::from_vertical_fov(vertical_fov, aspect_ratio, near, far);
    let expected = point;
    let projected_point = projection.project_point(&expected);
    let result = projection.unproject_point(&projected_point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_perspective_projection_fov_unproject_vector() {
    let vertical_fov = Degrees(72_f64);
    let aspect_ratio = 800_f64 / 600_f64;
    let near = 0.1_f64;
    let far = 100_f64;
    let vector = Vector3::new(-2_f64, 2_f64, -50_f64);
    let projection = Perspective3::from_vertical_fov(vertical_fov, aspect_ratio, near, far);
    let expected = vector;
    let projected_vector = projection.project_vector(&expected);
    let result = projection.unproject_vector(&projected_vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_perspective_projection_unproject_point() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let projection = Perspective3::new(left, right, bottom, top, near, far);
    let expected = Point3::new(-2_f64, 2_f64, -50_f64);
    let projected_point = projection.project_point(&expected);
    let result = projection.unproject_point(&projected_point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_perspective_projection_unproject_vector() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let projection = Perspective3::new(left, right, bottom, top, near, far);
    let expected = Vector3::new(-2_f64, 2_f64, -50_f64);
    let projected_vector = projection.project_vector(&expected);
    let result = projection.unproject_vector(&projected_vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_orthographic_projection_matrix() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let expected = Matrix4x4::new(
        1_f64 / 4_f64, 0_f64,          0_f64,            0_f64,
        0_f64,         1_f64 / 2_f64,  0_f64,            0_f64,
        0_f64,         0_f64,         -2_f64 / 99_f64,   0_f64,
        0_f64,         0_f64,         -101_f64 / 99_f64, 1_f64,
    );
    let result = Matrix4x4::from_orthographic(left, right, bottom, top, near, far);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_orthographic_projection_transformation() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let expected = Matrix4x4::new(
        1_f64 / 4_f64, 0_f64,          0_f64,            0_f64,
        0_f64,         1_f64 / 2_f64,  0_f64,            0_f64,
        0_f64,         0_f64,         -2_f64 / 99_f64,   0_f64,
        0_f64,         0_f64,         -101_f64 / 99_f64, 1_f64,
    );
    let orthographic = Orthographic3::new(left, right, bottom, top, near, far);
    let result = orthographic.matrix();

    assert_eq!(result, &expected);
}

#[rustfmt::skip]
#[test]
fn test_orthographic_projection_rectangular_parameters() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let orthographic = Orthographic3::new(left, right, bottom, top, near, far);

    assert_relative_eq!(orthographic.left(),   left,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(orthographic.right(),  right,  abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(orthographic.bottom(), bottom, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(orthographic.top(),    top,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(orthographic.near(),   near,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(orthographic.far(),    far,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_orthographic_projection_unproject_point() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let projection = Orthographic3::new(left, right, bottom, top, near, far);
    let expected = Point3::new(1_f64, 1_f64, 50_f64);
    let projected_point = projection.project_point(&expected);
    let result = projection.unproject_point(&projected_point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_orthographic_projection_unproject_vector() {
    let left = 4_f64;
    let right = 4_f64;
    let bottom = 2_f64;
    let top = 2_f64;
    let near = 1_f64;
    let far = 100_f64;
    let projection = Orthographic3::new(left, right, bottom, top, near, far);
    let expected = Vector3::new(1_f64, 1_f64, 50_f64);
    let projected_vector = projection.project_vector(&expected);
    let result = projection.unproject_vector(&projected_vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
