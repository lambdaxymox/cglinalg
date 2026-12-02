use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Point3,
    Vector3,
};
use cglinalg_transform::Scale3;

#[test]
fn test_scale_point() {
    let point = Point3::new(1_f64, 2_f64, 3_f64);
    let scale_vector = Vector3::new(10_f64, 20_f64, 30_f64);
    let scale = Scale3::from_nonuniform_scale(&scale_vector);
    let expected = Point3::new(10_f64, 40_f64, 90_f64);
    let result = scale.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_scale_vector() {
    let vector = Vector3::new(1_f64, 2_f64, 3_f64);
    let scale_vector = Vector3::new(10_f64, 20_f64, 30_f64);
    let scale = Scale3::from_nonuniform_scale(&scale_vector);
    let expected = Vector3::new(10_f64, 40_f64, 90_f64);
    let result = scale.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_inverse_scale_point() {
    let point = Point3::new(10_f64, 40_f64, 90_f64);
    let scale_vector = Vector3::new(10_f64, 20_f64, 30_f64);
    let scale = Scale3::from_nonuniform_scale(&scale_vector);
    let expected = Point3::new(1_f64, 2_f64, 3_f64);
    let result = scale.inverse_apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_inverse_scale_vector() {
    let vector = Vector3::new(10_f64, 40_f64, 90_f64);
    let scale_vector = Vector3::new(10_f64, 20_f64, 30_f64);
    let scale = Scale3::from_nonuniform_scale(&scale_vector);
    let expected = Vector3::new(1_f64, 2_f64, 3_f64);
    let result = scale.inverse_apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
