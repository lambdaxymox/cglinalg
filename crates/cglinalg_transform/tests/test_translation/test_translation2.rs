use cglinalg_core::{
    Point2,
    Vector2,
};
use cglinalg_transform::Translation2;

#[test]
fn test_translate_point() {
    let point = Point2::new(1_f64, 2_f64);
    let distance = Vector2::new(4_f64, 4_f64);
    let translation = Translation2::from_vector(&distance);
    let expected = Point2::new(1_f64 + 4_f64, 2_f64 + 4_f64);
    let result = translation.apply_point(&point);

    assert_eq!(result, expected);
}

/// A translation should not translate a vector.
#[test]
fn test_translate_vector() {
    let vector = Vector2::new(1_f64, 2_f64);
    let distance = Vector2::new(4_f64, 4_f64);
    let translation = Translation2::from_vector(&distance);
    let expected = vector;
    let result = translation.apply_vector(&vector);

    assert_eq!(result, expected);
}

#[test]
fn test_inverse_translate_point() {
    let point = Point2::new(1_f64, 2_f64);
    let distance = Vector2::new(4_f64, 4_f64);
    let translation = Translation2::from_vector(&distance);
    let expected = Point2::new(1_f64 - 4_f64, 2_f64 - 4_f64);
    let result = translation.inverse_apply_point(&point);

    assert_eq!(result, expected);
}

/// A translation should not translate a vector.
#[test]
fn test_inverse_translate_vector() {
    let vector = Vector2::new(1_f64, 2_f64);
    let distance = Vector2::new(4_f64, 4_f64);
    let translation = Translation2::from_vector(&distance);
    let expected = vector;
    let result = translation.inverse_apply_vector(&vector);

    assert_eq!(result, expected);
}

#[test]
fn test_translation_inverse() {
    let vector = Vector2::new(4_f64, 5_f64);
    let inverse_vector = -vector;
    let translation = Translation2::from_vector(&vector);
    let expected = Translation2::from_vector(&inverse_vector);
    let result = translation.inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_translation_identity() {
    let zero: Vector2<f64> = Vector2::zero();
    let result = Translation2::from_vector(&zero);
    let expected = Translation2::identity();

    assert_eq!(result, expected);
}

#[test]
fn test_translation_between_points() {
    let point1 = Point2::new(1_f64, 2_f64);
    let point2 = Point2::new(5_f64, 6_f64);
    let diff = Vector2::new(4_f64, 4_f64);
    let expected = Translation2::from_vector(&diff);
    let result = Translation2::between_points(&point1, &point2);

    assert_eq!(result, expected);
}

#[test]
fn test_translation_between_vectors() {
    let vector1 = Vector2::new(1_f64, 2_f64);
    let vector2 = Vector2::new(5_f64, 6_f64);
    let diff = Vector2::new(4_f64, 4_f64);
    let expected = Translation2::from_vector(&diff);
    let result = Translation2::between_vectors(&vector1, &vector2);

    assert_eq!(result, expected);
}

#[test]
fn test_translation_multiplication_point() {
    let point = Point2::new(1_f64, 2_f64);
    let distance = Vector2::new(4_f64, 4_f64);
    let translation = Translation2::from_vector(&distance);
    let expected = Point2::new(1_f64 + 4_f64, 2_f64 + 4_f64);
    let result = translation * point;

    assert_eq!(result, expected);
}
