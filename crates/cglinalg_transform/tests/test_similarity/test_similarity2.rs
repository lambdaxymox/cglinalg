use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix3x3,
    Point2,
    Vector2,
};
use cglinalg_transform::{
    Isometry2,
    Rotation2,
    Similarity2,
    Translation2,
};
use cglinalg_trigonometry::{
    Angle,
    Degrees,
    Radians,
};

use core::f64;

#[test]
fn test_from_translation() {
    let translation = Translation2::new(1_f64, 2_f64);
    let similarity = Similarity2::from_translation(&translation);
    let point = Point2::new(5_f64, 5_f64);
    let expected = Point2::new(6_f64, 7_f64);
    let result = similarity.apply_point(&point);

    assert_eq!(result, expected);
}

#[test]
fn test_from_rotation() {
    let angle = Radians(f64::consts::FRAC_PI_4);
    let rotation = Rotation2::from_angle(angle);
    let similarity = Similarity2::from_rotation(&rotation);
    let vector = Vector2::new(2_f64, 0_f64);
    let expected = Vector2::new(f64::sqrt(2_f64), f64::sqrt(2_f64));
    let result = similarity.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle() {
    let angle = Degrees(90_f64);
    let similarity = Similarity2::from_angle(angle);
    let unit_x = Vector2::unit_x();
    let unit_y = Vector2::unit_y();
    let expected = unit_y;
    let result = similarity.apply_vector(&unit_x);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_isometry() {
    let angle = Radians(f64::consts::FRAC_PI_3);
    let distance = Vector2::new(5_f64, 5_f64);
    let isometry = Isometry2::from_angle_translation(angle, &distance);
    let similarity = Similarity2::from_isometry(&isometry);
    let point = Point2::new(2_f64, 0_f64);
    let expected = Point2::new(6_f64, f64::sqrt(3_f64) + 5_f64);
    let result = similarity.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix() {
    let scale = 2_f64;
    let angle = Degrees(72_f64);
    let rotation = Rotation2::from_angle(angle);
    let translation = Translation2::new(2_f64, 3_f64);
    let similarity = Similarity2::from_parts(&translation, &rotation, scale);
    let expected = Matrix3x3::new(
         scale * angle.cos(), scale * angle.sin(), 0_f64,
        -scale * angle.sin(), scale * angle.cos(), 0_f64,
         2_f64,               3_f64,               1_f64,
    );
    let result = similarity.to_affine_matrix();

    assert_eq!(result, expected);
}

#[test]
fn test_identity() {
    let similarity = Similarity2::identity();
    let point = Point2::new(1_f64, 2_f64);

    assert_eq!(similarity * point, point);
}

#[test]
fn test_inverse() {
    let scale = 5_f64;
    let angle = Degrees(72_f64);
    let distance = Vector2::new(1_f64, 2_f64);
    let translation = Translation2::from_vector(&distance);
    let rotation = Rotation2::from_angle(angle);
    let similarity = Similarity2::from_parts(&translation, &rotation, scale);
    let similarity_inv = similarity.inverse();
    let point = Point2::new(1_f64, 2_f64);
    let expected = point;
    let transformed_point = similarity.apply_point(&point);
    let result = similarity_inv.apply_point(&transformed_point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_inverse_mut() {
    let scale = 5_f64;
    let angle = Degrees(72_f64);
    let distance = Vector2::new(1_f64, 2_f64);
    let translation = Translation2::from_vector(&distance);
    let rotation = Rotation2::from_angle(angle);
    let similarity = Similarity2::from_parts(&translation, &rotation, scale);
    let mut similarity_mut = similarity;
    similarity_mut.inverse_mut();
    let point = Point2::new(1_f64, 2_f64);
    let expected = point;
    let transformed_point = similarity.apply_point(&point);
    let result = similarity_mut.apply_point(&transformed_point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_inverse_apply_point() {
    let scale = 12_f64;
    let angle = Radians(f64::consts::FRAC_PI_2);
    let distance = Vector2::new(2_f64, 2_f64);
    let translation = Translation2::from_vector(&distance);
    let rotation = Rotation2::from_angle(angle);
    let similarity = Similarity2::from_parts(&translation, &rotation, scale);
    let point = Point2::new(1_f64, 2_f64);
    let expected = point;
    let transformed_point = similarity.apply_point(&point);
    let result = similarity.inverse_apply_point(&transformed_point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_inverse_apply_vector() {
    let scale = 12_f64;
    let angle = Radians(f64::consts::FRAC_PI_2);
    let distance = Vector2::new(1_f64, 1_f64);
    let translation = Translation2::from_vector(&distance);
    let rotation = Rotation2::from_angle(angle);
    let similarity = Similarity2::from_parts(&translation, &rotation, scale);
    let vector = Vector2::unit_x();
    let expected = vector;
    let transformed_vector = similarity.apply_vector(&vector);
    let result = similarity.inverse_apply_vector(&transformed_vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_apply_point() {
    let scale = 12_f64;
    let angle = Radians(f64::consts::FRAC_PI_2);
    let distance = Vector2::new(2_f64, 2_f64);
    let translation = Translation2::from_vector(&distance);
    let rotation = Rotation2::from_angle(angle);
    let similarity = Similarity2::from_parts(&translation, &rotation, scale);
    let point = Point2::new(1_f64, 2_f64);
    let expected = Point2::new(-22_f64, 14_f64);
    let result = similarity.apply_point(&point);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_apply_vector() {
    let scale = 12_f64;
    let angle = Radians(f64::consts::FRAC_PI_2);
    let distance = Vector2::new(1_f64, 1_f64);
    let translation = Translation2::from_vector(&distance);
    let rotation = Rotation2::from_angle(angle);
    let similarity = Similarity2::from_parts(&translation, &rotation, scale);
    let vector = Vector2::unit_x();
    let expected = scale * Vector2::unit_y();
    let result = similarity.apply_vector(&vector);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_scale_multiplication() {
    let scale1 = Similarity2::from_scale(12_f64);
    let scale2 = Similarity2::from_scale(34_f64);
    let expected = Similarity2::from_scale(12_f64 * 34_f64);
    let result = scale1 * scale2;

    assert_eq!(result, expected);
}
