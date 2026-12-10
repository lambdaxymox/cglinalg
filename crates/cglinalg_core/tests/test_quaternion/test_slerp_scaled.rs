use approx_cmp::{assert_relative_eq, assert_ulps_eq};
use cglinalg_core::{
    Quaternion,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled01() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled02() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled03() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled04() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled05() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -1_f64 / f64::sqrt(6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled06() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -1_f64 / f64::sqrt(6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled07() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64),  -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled08() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64),  -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled09() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = -unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64), -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled10() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = -unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled11() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = -unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64), -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(1_f64 / f64::sqrt(3_f64), -(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -(f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new((f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), -1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled12() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) < 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) < 0_f64);
    assert_ulps_eq!(q0.dot(&q1), -2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = -unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled13() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled14() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled15() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_slerp_quaternion_scaled16() {
    let scale_q0 = 2_f64;
    let scale_q1 = 2_f64;
    let unit_q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let unit_q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q0 = scale_q0 * unit_q0;
    let q1 = scale_q1 * unit_q1;

    assert!(unit_q0.dot(&unit_q1) > 0_f64);
    assert_ulps_eq!(unit_q0.dot(&unit_q1), 1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert!(q0.dot(&q1) > 0_f64);
    assert_ulps_eq!(q0.dot(&q1), 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_00 = unit_q0;
    let expected_1_00 = unit_q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-(f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 1_f64 / f64::sqrt(3_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        (f64::sqrt(3_f64) + 1_f64) / (2_f64 * f64::sqrt(3_f64)),
        Vector3::new(-1_f64 / f64::sqrt(3_f64), (f64::sqrt(3_f64) - 1_f64) / (2_f64 * f64::sqrt(3_f64)), 0_f64),
    );

    assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.slerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
