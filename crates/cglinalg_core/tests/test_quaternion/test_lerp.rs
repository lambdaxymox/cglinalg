use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Normed,
    Quaternion,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_lerp_interpolation1() {
    let q1 = Quaternion::new(1_f64, 1_f64, 1_f64, 1_f64);
    let q2 = Quaternion::new(2_f64, 2_f64, 2_f64, 2_f64);

    let expected_0_50 = Quaternion::new(1.5_f64,  1.5_f64,  1.5_f64,  1.5_f64);
    let expected_0_25 = Quaternion::new(1.25_f64, 1.25_f64, 1.25_f64, 1.25_f64);
    let expected_0_75 = Quaternion::new(1.75_f64, 1.75_f64, 1.75_f64, 1.75_f64);

    assert_eq!(q1.lerp(&q2, 0.0_f64), q1);
    assert_eq!(q1.lerp(&q2, 1.0_f64), q2);
    assert_eq!(q1.lerp(&q2, 0.5_f64), expected_0_50);
    assert_eq!(q1.lerp(&q2, 0.25_f64), expected_0_25);
    assert_eq!(q1.lerp(&q2, 0.75_f64), expected_0_75);
}

#[test]
fn test_lerp_interpolation2() {
    let q1 = Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 0_f64));
    let q2 = Quaternion::from_parts(5_f64, Vector3::new(1_f64, 1_f64, 3_f64));

    let expected_0_50 = Quaternion::new(3.0_f64, 1.0_f64, 1.0_f64, 1.5_f64);
    let expected_0_25 = Quaternion::new(2.0_f64, 1.0_f64, 1.0_f64, 0.75_f64);
    let expected_0_75 = Quaternion::new(4.0_f64, 1.0_f64, 1.0_f64, 2.25_f64);

    assert_eq!(q1.lerp(&q2, 0.0_f64), q1);
    assert_eq!(q1.lerp(&q2, 1.0_f64), q2);
    assert_eq!(q1.lerp(&q2, 0.5_f64), expected_0_50);
    assert_eq!(q1.lerp(&q2, 0.25_f64), expected_0_25);
    assert_eq!(q1.lerp(&q2, 0.75_f64), expected_0_75);
}

#[test]
fn test_lerp_interpolation3() {
    let q1 = Quaternion::new(-1_f64, -1_f64, -1_f64, -1_f64);
    let q2 = Quaternion::new( 1_f64,  2_f64,  3_f64,  4_f64);

    let expected_0_50 = Quaternion::new( 0.0_f64,  0.5_f64,  1.0_f64, 1.5_f64);
    let expected_0_25 = Quaternion::new(-0.5_f64, -0.25_f64, 0.0_f64, 0.25_f64);
    let expected_0_75 = Quaternion::new( 0.5_f64,  1.25_f64, 2.0_f64, 2.75_f64);

    assert_eq!(q1.lerp(&q2, 0.0_f64), q1);
    assert_eq!(q1.lerp(&q2, 1.0_f64), q2);
    assert_eq!(q1.lerp(&q2, 0.5_f64), expected_0_50);
    assert_eq!(q1.lerp(&q2, 0.25_f64), expected_0_25);
    assert_eq!(q1.lerp(&q2, 0.75_f64), expected_0_75);
}
