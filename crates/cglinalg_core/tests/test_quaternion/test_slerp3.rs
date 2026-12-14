use approx_cmp::{
    assert_relative_eq,
    assert_ulps_eq,
};
use cglinalg_core::{
    Quaternion,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_01() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_02() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_03() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_04() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_05() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_06() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_07() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_08() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_09() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_10() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_11() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_12() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = -q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_13() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_14() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -(3_f64 - f64::sqrt(3_f64)) / 6_f64, 1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(3_f64), (3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_15() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion3_16() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );

    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(q0.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(q1.norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, (3_f64 - f64::sqrt(3_f64)) / 6_f64, -1_f64 / f64::sqrt(3_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        (3_f64 + f64::sqrt(3_f64)) / 6_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(3_f64), -(3_f64 - f64::sqrt(3_f64)) / 6_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_cos_arc_cos_value1() {
    let angle_over_two = 0.6154797086703873_f64;
    let expected = f64::sqrt(2_f64 / 3_f64);
    let result = f64::cos(angle_over_two);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}

#[test]
fn test_sin_arc_cos_value1() {
    let angle_over_two = 0.6154797086703873_f64;
    let expected = f64::sqrt(1_f64 / 3_f64);
    let result = f64::sin(angle_over_two);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}

#[test]
fn test_cos_arc_cos_value2() {
    let angle_over_two = 0.6621452356455523_f64;
    let expected = (3_f64 + f64::sqrt(3_f64)) / 6_f64;
    let result = f64::cos(angle_over_two);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}
