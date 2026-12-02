use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_lerp_interpolation1() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 1_f64, 1_f64, 1_f64),
        Quaternion::new(2_f64, 3_f64, 4_f64, 5_f64),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(2_f64, 2_f64, 2_f64, 2_f64),
        Quaternion::new(4_f64, 6_f64, 8_f64, 10_f64),
    );
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::new(1.5_f64, 1.5_f64, 1.5_f64, 1.5_f64),
        Quaternion::new(3.0_f64, 4.5_f64, 6.0_f64, 7.5_f64),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::new(1.25_f64, 1.25_f64, 1.25_f64, 1.25_f64),
        Quaternion::new(2.5_f64,  3.75_f64, 5.0_f64,  6.25_f64),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::new(1.75_f64, 1.75_f64, 1.75_f64, 1.75_f64),
        Quaternion::new(3.5_f64,  5.25_f64, 7.0_f64,  8.75_f64),
    );

    assert_eq!(qq1.lerp(&qq2, 0.0_f64),  qq1);
    assert_eq!(qq1.lerp(&qq2, 1.0_f64),  qq2);
    assert_eq!(qq1.lerp(&qq2, 0.5_f64),  expected_0_50);
    assert_eq!(qq1.lerp(&qq2, 0.25_f64), expected_0_25);
    assert_eq!(qq1.lerp(&qq2, 0.75_f64), expected_0_75);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_lerp_interpolation2() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 0_f64, Vector3::new(-1_f64,  1_f64,  0_f64)),
        Quaternion::from_parts( 1_f64, Vector3::new( 0_f64, -1_f64,  1_f64)),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::from_parts(-2_f64, Vector3::new( 1_f64, -1_f64,  0_f64)),
        Quaternion::from_parts( 3_f64, Vector3::new( 0_f64,  1_f64, -1_f64)),
    );
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::from_parts(-1.0_f64, Vector3::new( 0.0_f64,  0.0_f64,  0.0_f64)),
        Quaternion::from_parts( 2.0_f64, Vector3::new( 0.0_f64,  0.0_f64,  0.0_f64)),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::from_parts(-0.5_f64, Vector3::new(-0.5_f64,  0.5_f64,  0.0_f64)),
        Quaternion::from_parts( 1.5_f64, Vector3::new( 0.0_f64, -0.5_f64,  0.5_f64)),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::from_parts(-1.5_f64, Vector3::new( 0.5_f64, -0.5_f64,  0.0_f64)),
        Quaternion::from_parts( 2.5_f64, Vector3::new( 0.0_f64,  0.5_f64, -0.5_f64)),
    );

    assert_eq!(qq1.lerp(&qq2, 0.0_f64),  qq1);
    assert_eq!(qq1.lerp(&qq2, 1.0_f64),  qq2);
    assert_eq!(qq1.lerp(&qq2, 0.5_f64),  expected_0_50);
    assert_eq!(qq1.lerp(&qq2, 0.25_f64), expected_0_25);
    assert_eq!(qq1.lerp(&qq2, 0.75_f64), expected_0_75);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_lerp_interpolation3() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts(-10_f64, Vector3::new(-1_f64,  1_f64, 0_f64)),
        Quaternion::from_parts( 4_f64,  Vector3::new( 0_f64, -1_f64, 1_f64)),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::from_parts( 2_f64, Vector3::new(-10_f64, -20_f64,   0_f64)),
        Quaternion::from_parts(-3_f64, Vector3::new( 10_f64,  1_f64,  -10_f64)),
    );
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::from_parts(-4.0_f64, Vector3::new(-5.5_f64, -9.5_f64,  0.0_f64)),
        Quaternion::from_parts( 0.5_f64, Vector3::new( 5.0_f64,  0.0_f64, -4.5_f64)),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::from_parts(-7.0_f64,  Vector3::new(-3.25_f64, -4.25_f64,  0.0_f64)),
        Quaternion::from_parts( 2.25_f64, Vector3::new( 2.5_f64,  -0.5_f64,  -1.75_f64)),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::from_parts(-1.0_f64,  Vector3::new(-7.75_f64, -14.75_f64,  0.0_f64)),
        Quaternion::from_parts(-1.25_f64, Vector3::new( 7.5_f64,   0.5_f64,   -7.25_f64)),
    );

    assert_eq!(qq1.lerp(&qq2, 0.0_f64),  qq1);
    assert_eq!(qq1.lerp(&qq2, 1.0_f64),  qq2);
    assert_eq!(qq1.lerp(&qq2, 0.5_f64),  expected_0_50);
    assert_eq!(qq1.lerp(&qq2, 0.25_f64), expected_0_25);
    assert_eq!(qq1.lerp(&qq2, 0.75_f64), expected_0_75);
}
