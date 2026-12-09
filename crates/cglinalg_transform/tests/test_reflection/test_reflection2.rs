use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Point2,
    Unit,
    Vector2,
};
use cglinalg_transform::Reflection2;

#[rustfmt::skip]
#[test]
fn test_reflection_normal_x_basis_vectors() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_x());
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let unit_x = Vector2::unit_x();
    let unit_y = Vector2::unit_y();

    assert_eq!(reflection.apply_vector(&unit_x),    -unit_x);
    assert_eq!(reflection.apply_vector(&(-unit_x)),  unit_x);
    assert_eq!(reflection.apply_vector(&unit_y),     unit_y);
    assert_eq!(reflection.apply_vector(&(-unit_y)), -unit_y);
}

#[rustfmt::skip]
#[test]
fn test_reflection_normal_y_basis_vectors() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_y());
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let unit_x = Vector2::unit_x();
    let unit_y = Vector2::unit_y();

    assert_eq!(reflection.apply_vector(&unit_x),     unit_x);
    assert_eq!(reflection.apply_vector(&(-unit_x)), -unit_x);
    assert_eq!(reflection.apply_vector(&unit_y),    -unit_y);
    assert_eq!(reflection.apply_vector(&(-unit_y)),  unit_y);
}

#[test]
fn test_reflection_x_line_point1() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_y());
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let point = Point2::new(1_f64, 1_f64);
    let expected = Point2::new(1_f64, -1_f64);
    let result = reflection.apply_point(&point);

    assert_eq!(result, expected);
}

#[test]
fn test_reflection_x_line_vector1() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_y());
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let vector = Vector2::new(1_f64, 1_f64);
    let expected = Vector2::new(1_f64, -1_f64);
    let result = reflection.apply_vector(&vector);

    assert_eq!(result, expected);
}

#[test]
fn test_reflection_y_line_point1() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_x());
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let point = Point2::new(1_f64, 1_f64);
    let expected = Point2::new(-1_f64, 1_f64);
    let result = reflection.apply_point(&point);

    assert_eq!(result, expected);
}

#[test]
fn test_reflection_y_line_vector1() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_x());
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let vector = Vector2::new(1_f64, 1_f64);
    let expected = Vector2::new(-1_f64, 1_f64);
    let result = reflection.apply_vector(&vector);

    assert_eq!(result, expected);
}

/// Test the reflection through the line `y = x`.
/// Note that there is an ambiguity in the choice of normal to a line in
/// two dimensions. We can choose either a normal vector or its negation
/// to construct the reflection and get the same reflection.
#[rustfmt::skip]
#[test]
fn test_reflection_line_through_origin_point1() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::new(
        -1_f64 / f64::sqrt(2_f64),
         1_f64 / f64::sqrt(2_f64),
    ));
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let point = Point2::new(2_f64, 1_f64);
    let expected = Point2::new(1_f64, 2_f64);
    let result = reflection.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = x`.
/// Note that there is an ambiguity in the choice of normal to a line in
/// two dimensions. We can choose either a normal vector or its negation
/// to construct the reflection and get the same reflection.
#[rustfmt::skip]
#[test]
fn test_reflection_line_through_origin_vector1() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::new(
        -1_f64 / f64::sqrt(2_f64),
         1_f64 / f64::sqrt(2_f64),
    ));
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let vector = Vector2::new(2_f64, 1_f64);
    let expected = Vector2::new(1_f64, 2_f64);
    let result = reflection.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = x`.
/// Note that there is an ambiguity in the choice of normal to a line in
/// two dimensions. We can choose either a normal vector or its negation
/// to construct the reflection and get the same reflection.
#[rustfmt::skip]
#[test]
fn test_reflection_line_through_origin_point2() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(-Vector2::new(
        -1_f64 / f64::sqrt(2_f64),
         1_f64 / f64::sqrt(2_f64),
    ));
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let point = Point2::new(2_f64, 1_f64);
    let expected = Point2::new(1_f64, 2_f64);
    let result = reflection.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = x`.
/// Note that there is an ambiguity in the choice of normal to a line in
/// two dimensions. We can choose either a normal vector or its negation
/// to construct the reflection and get the same reflection.
#[rustfmt::skip]
#[test]
fn test_reflection_line_through_origin_vector2() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(-Vector2::new(
        -1_f64 / f64::sqrt(2_f64),
         1_f64 / f64::sqrt(2_f64),
    ));
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let vector = Vector2::new(2_f64, 1_f64);
    let expected = Vector2::new(1_f64, 2_f64);
    let result = reflection.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = x`.
/// Note that there is an ambiguity in the choice of normal to a line in
/// two dimensions. We can choose either a normal vector or its negation
/// to construct the reflection and get the same reflection.
#[rustfmt::skip]
#[test]
fn test_reflection_line_through_origin_point3() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::new(
        -1_f64 / f64::sqrt(2_f64),
         1_f64 / f64::sqrt(2_f64),
    ));
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let point = Point2::new(2_f64, 2_f64);
    let expected = Point2::new(2_f64, 2_f64);
    let result = reflection.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = x`.
/// Note that there is an ambiguity in the choice of normal to a line in
/// two dimensions. We can choose either a normal vector or its negation
/// to construct the reflection and get the same reflection.
#[rustfmt::skip]
#[test]
fn test_reflection_line_through_origin_vector3() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::new(
        -1_f64 / f64::sqrt(2_f64),
         1_f64 / f64::sqrt(2_f64),
    ));
    let bias = Point2::origin();
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let vector = Vector2::new(2_f64, 2_f64);
    let expected = Vector2::new(2_f64, 2_f64);
    let result = reflection.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = (1/2)*x + 1`.
#[rustfmt::skip]
#[test]
fn test_reflection_arbitrary_line_point() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::new(
        -1_f64 / 2_f64,
         1_f64,
    ));
    let bias = Point2::new(0_f64, 1_f64);
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let point = Point2::new(1_f64, 1_f64);
    let expected = Point2::new(3_f64 / 5_f64, 9_f64 / 5_f64);
    let result = reflection.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = (1/2)*x + 1.
#[rustfmt::skip]
#[test]
fn test_reflection_arbitrary_line_vector() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::new(
        -1_f64 / 2_f64,
         1_f64,
    ));
    let bias = Point2::new(0_f64, 1_f64);
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let vector = Vector2::new(1_f64, 1_f64);
    let expected = Vector2::new(7_f64 / 5_f64, 1_f64 / 5_f64);
    let result = reflection.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

/// Test the reflection through the line `y = (1/2)*x + 1.
#[rustfmt::skip]
#[test]
fn test_reflection_arbitrary_line_matrix_determinant() {
    let normal: Unit<Vector2<f64>> = Unit::from_value(Vector2::new(
        -1_f64 / 2_f64,
         1_f64,
    ));
    let bias = Point2::new(0_f64, 1_f64);
    let reflection = Reflection2::from_normal_bias(&normal, &bias);
    let expected = -1_f64;
    let result = reflection.to_affine_matrix().determinant();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
