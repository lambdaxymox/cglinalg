use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Point2,
    Vector2,
};
use cglinalg_transform::Scale2;

#[test]
fn test_scale_point() {
    let point = Point2::new(1_f64, 2_f64);
    let scale_vector = Vector2::new(10_f64, 20_f64);
    let scale = Scale2::from_nonuniform_scale(&scale_vector);
    let expected = Point2::new(10_f64, 40_f64);
    let result = scale.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_scale_vector() {
    let vector = Vector2::new(1_f64, 2_f64);
    let scale_vector = Vector2::new(10_f64, 20_f64);
    let scale = Scale2::from_nonuniform_scale(&scale_vector);
    let expected = Vector2::new(10_f64, 40_f64);
    let result = scale.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_inverse_scale_point() {
    let point = Point2::new(10_f64, 40_f64);
    let scale_vector = Vector2::new(10_f64, 20_f64);
    let scale = Scale2::from_nonuniform_scale(&scale_vector);
    let expected = Point2::new(1_f64, 2_f64);
    let result = scale.inverse_apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_inverse_scale_vector() {
    let vector = Vector2::new(10_f64, 40_f64);
    let scale_vector = Vector2::new(10_f64, 20_f64);
    let scale = Scale2::from_nonuniform_scale(&scale_vector);
    let expected = Vector2::new(1_f64, 2_f64);
    let result = scale.inverse_apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
