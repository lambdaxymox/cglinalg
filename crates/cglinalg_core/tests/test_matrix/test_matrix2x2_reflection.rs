use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix2x2,
    Unit,
    Vector2,
};

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_reflection_x_axis1() {
    // The y-axis is the normal vector to the plane of the x-axis.
    let normal = Unit::from_value(Vector2::unit_y());
    let expected = Matrix2x2::new(
        1_f64,  0_f64,
        0_f64, -1_f64,
    );
    let result = Matrix2x2::from_reflection(&normal);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_reflection_x_axis2() {
    // The y-axis is the normal vector to the plane of the x-axis.
    let normal = Unit::from_value(-Vector2::unit_y());
    let expected = Matrix2x2::new(
        1_f64,  0_f64,
        0_f64, -1_f64,
    );
    let result = Matrix2x2::from_reflection(&normal);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_reflection_y_axis1() {
    // The y-axis is the normal vector to the plane of the y-axis.
    let normal = Unit::from_value(Vector2::unit_x());
    let expected = Matrix2x2::new(
        -1_f64, 0_f64,
         0_f64, 1_f64,
    );
    let result = Matrix2x2::from_reflection(&normal);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the **x-axis**.
/// In two dimensions there is an ambiguity in the orientation of the line
/// segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_reflection_y_axis2() {
    // The y-axis is the normal vector to the plane of the y-axis.
    let normal = Unit::from_value(-Vector2::unit_x());
    let expected = Matrix2x2::new(
        -1_f64, 0_f64,
         0_f64, 1_f64,
    );
    let result = Matrix2x2::from_reflection(&normal);

    assert_eq!(result, expected);
}

/// Construct a reflection matrix test case for reflection about the
/// line `y - x = 0`. In two dimensions there is an ambiguity in the orientation
/// of the line segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_reflection_from_plane1() {
    let normal = Unit::from_value(
        Vector2::new(f64::sqrt(2_f64)/ 2_f64, -f64::sqrt(2_f64) / 2_f64)
    );
    let expected = Matrix2x2::new(
        0_f64, 1_f64,
        1_f64, 0_f64,
    );
    let result = Matrix2x2::from_reflection(&normal);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Construct a reflection matrix test case for reflection about the
/// line `y - x = 0`. In two dimensions there is an ambiguity in the orientation
/// of the line segment; there are two possible normal vectors for the line.
#[rustfmt::skip]
#[test]
fn test_from_reflection_from_plane2() {
    let normal = Unit::from_value(
        Vector2::new(-f64::sqrt(2_f64)/ 2_f64, f64::sqrt(2_f64) / 2_f64)
    );
    let expected = Matrix2x2::new(
        0_f64, 1_f64,
        1_f64, 0_f64,
    );
    let result = Matrix2x2::from_reflection(&normal);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
