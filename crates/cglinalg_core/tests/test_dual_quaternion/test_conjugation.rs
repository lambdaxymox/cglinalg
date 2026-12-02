use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector3,
};

#[test]
fn test_conjugate_star() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
        Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(2_i32, -3_i32, -4_i32)),
        Quaternion::from_parts(-5_i32, Vector3::new(-6_i32, 7_i32, 8_i32)),
    );
    let result = dual_quaternion.conjugate_star();

    assert_eq!(result, expected);
}

#[test]
fn test_conjugate_bar() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
        Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
        Quaternion::from_parts(5_i32, Vector3::new(-6_i32, 7_i32, 8_i32)),
    );
    let result = dual_quaternion.conjugate_bar();

    assert_eq!(result, expected);
}

#[test]
fn test_conjugate_cross() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
        Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(2_i32, -3_i32, -4_i32)),
        Quaternion::from_parts(5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
    );
    let result = dual_quaternion.conjugate_cross();

    assert_eq!(result, expected);
}

#[test]
fn test_conjugate_cross_equals_conjugate_bar_conjugate_star() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
        Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
    );
    let expected = dual_quaternion.conjugate_star().conjugate_bar();
    let result = dual_quaternion.conjugate_cross();

    assert_eq!(result, expected);
}
