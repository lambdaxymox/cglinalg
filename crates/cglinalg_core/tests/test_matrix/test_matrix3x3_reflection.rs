use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix3x3,
    Point2,
    Unit,
    Vector2,
    Vector3,
};

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_x_axis1() {
    // The y-axis is the normal vector to the plane of the x-axis.
    let bias = Point2::origin();
    let normal = Unit::from_value(Vector2::unit_y());
    let expected = Matrix3x3::new(
        1_f64,  0_f64, 0_f64,
        0_f64, -1_f64, 0_f64,
        0_f64,  0_f64, 1_f64,
    );
    let result = Matrix3x3::from_affine_reflection(&normal, &bias);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_x_axis2() {
    // The y-axis is the normal vector to the plane of the x-axis.
    let bias = Point2::origin();
    let normal = Unit::from_value(-Vector2::unit_y());
    let expected = Matrix3x3::new(
        1_f64,  0_f64, 0_f64,
        0_f64, -1_f64, 0_f64,
        0_f64,  0_f64, 1_f64,
    );
    let result = Matrix3x3::from_affine_reflection(&normal, &bias);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_y_axis1() {
    // The y-axis is the normal vector to the plane of the y-axis.
    let bias = Point2::origin();
    let normal = Unit::from_value(Vector2::unit_x());
    let expected = Matrix3x3::new(
        -1_f64, 0_f64, 0_f64,
         0_f64, 1_f64, 0_f64,
         0_f64, 0_f64, 1_f64,
    );
    let result = Matrix3x3::from_affine_reflection(&normal, &bias);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_y_axis2() {
    // The y-axis is the normal vector to the plane of the y-axis.
    let bias = Point2::origin();
    let normal = Unit::from_value(-Vector2::unit_x());
    let expected = Matrix3x3::new(
        -1_f64, 0_f64, 0_f64,
         0_f64, 1_f64, 0_f64,
         0_f64, 0_f64, 1_f64,
    );
    let result = Matrix3x3::from_affine_reflection(&normal, &bias);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the
/// line `y - x = 0`. In two dimensions there is an ambiguity in the
/// orientation of the line segment; there are two possible normal vectors
/// for the line.
#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_from_plane1() {
    let bias = Point2::origin();
    let normal = Unit::from_value(
        Vector2::new(f64::sqrt(2_f64)/ 2_f64, -f64::sqrt(2_f64) / 2_f64)
    );
    let expected = Matrix3x3::new(
        0_f64, 1_f64, 0_f64,
        1_f64, 0_f64, 0_f64,
        0_f64, 0_f64, 1_f64,
    );
    let result = Matrix3x3::from_affine_reflection(&normal, &bias);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Construct a reflection matrix test case for reflection about the
/// line `y - x = 0`. In two dimensions there is an ambiguity in the
/// orientation of the line segment; there are two possible normal vectors
/// for the line.
#[rustfmt::skip]
#[test]
fn test_from_affine_reflection_from_plane2() {
    let bias = Point2::origin();
    let normal = Unit::from_value(
        Vector2::new(-f64::sqrt(2_f64)/ 2_f64, f64::sqrt(2_f64) / 2_f64)
    );
    let expected = Matrix3x3::new(
        0_f64, 1_f64, 0_f64,
        1_f64, 0_f64, 0_f64,
        0_f64, 0_f64, 1_f64,
    );
    let result = Matrix3x3::from_affine_reflection(&normal, &bias);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Construct an affine reflection matrix about the line `y = (1/2)x + 2`.
/// This line does not cross the origin.
#[test]
fn test_from_affine_reflection_from_line_that_does_not_cross_origin1() {
    // We can always choose the y-intercept as the known point.
    let bias = Point2::new(0_f64, 2_f64);
    let normal = Unit::from_value(Vector2::new(-1_f64 / f64::sqrt(5_f64), 2_f64 / f64::sqrt(5_f64)));
    let matrix = Matrix3x3::from_affine_reflection(&normal, &bias);
    let vector = Vector3::new(1_f64, 0_f64, 1_f64);
    let expected = Vector3::new(-1_f64, 4_f64, 1_f64);
    let result = matrix * vector;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Construct an affine reflection matrix about the line `y = (1/2)x + 2`.
/// This line does not cross the origin.
#[test]
fn test_from_affine_reflection_from_line_that_does_not_cross_origin2() {
    // We can always choose the y-intercept as the known point.
    let bias = Point2::new(0_f64, 2_f64);
    let normal = Unit::from_value(Vector2::new(1_f64 / f64::sqrt(5_f64), -2_f64 / f64::sqrt(5_f64)));
    let matrix = Matrix3x3::from_affine_reflection(&normal, &bias);
    let vector = Vector3::new(1_f64, 0_f64, 1_f64);
    let expected = Vector3::new(-1_f64, 4_f64, 1_f64);
    let result = matrix * vector;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_from_reflection_xy_plane() {
    let normal = Unit::from_value(Vector3::unit_z());
    let expected = Matrix3x3::new(
        1_f64, 0_f64,  0_f64,
        0_f64, 1_f64,  0_f64,
        0_f64, 0_f64, -1_f64,
    );
    let result = Matrix3x3::from_reflection(&normal);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_reflection_zx_plane() {
    let normal = Unit::from_value(-Vector3::unit_y());
    let expected = Matrix3x3::new(
        1_f64,  0_f64, 0_f64,
        0_f64, -1_f64, 0_f64,
        0_f64,  0_f64, 1_f64,
    );
    let result = Matrix3x3::from_reflection(&normal);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_from_reflection_yz_plane() {
    let normal = Unit::from_value(Vector3::unit_x());
    let expected = Matrix3x3::new(
        -1_f64, 0_f64, 0_f64,
         0_f64, 1_f64, 0_f64,
         0_f64, 0_f64, 1_f64,
    );
    let result = Matrix3x3::from_reflection(&normal);

    assert_eq!(result, expected);
}
