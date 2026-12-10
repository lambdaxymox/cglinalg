use cglinalg_core::Quaternion;

#[test]
fn test_inverse() {
    let quaternion = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);
    let norm = 30_f64;
    let expected = Quaternion::new(1_f64, -2_f64, -3_f64, -4_f64) / norm;
    let result = quaternion.try_inverse().unwrap();

    assert_eq!(result, expected);
}

#[test]
fn test_is_invertible() {
    let quaternion = Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64);

    assert!(quaternion.is_invertible());
}

#[test]
fn test_non_invertible_quaternion() {
    let quaternion: Quaternion<f64> = Quaternion::zero();
    let expected = None;
    let result = quaternion.try_inverse();

    assert_eq!(result, expected);
}

#[test]
fn test_non_invertible_quaternion_is_not_invertible() {
    let quaternion: Quaternion<f64> = Quaternion::zero();

    assert!(!quaternion.is_invertible());
}
