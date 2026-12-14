use approx_cmp::{
    assert_relative_eq,
    assert_ulps_eq,
};
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector3,
};

use core::f64;

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_01() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_02() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64)
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_03() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_04() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_05() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_06() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_07() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_08() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_09() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_10() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_11() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, 1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_12() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-0_f64, 0_f64, -1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_13() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_14() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64, 0_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_15() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, -1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_16() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, 1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_17() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_18() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_19() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, 1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_20() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, -1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_21() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_22() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64, 0_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_23() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, -1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, -f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_dual_quaternion4_24() {
    let qq0 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64),
    ));
    let qq1 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64),
    ));

    assert!(qq0.real.dot(&qq1.real) < 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), -1_f64 / 2_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_00 = qq0;
    let expected_1_00 = -qq1;
    let expected_0_50 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, 1_f64),
    ));
    let expected_0_25 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));
    let expected_0_75 = DualQuaternion::from_real(Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64),
    ));

    assert_ulps_eq!(expected_0_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(expected_0_00.real.dot(&expected_0_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_1_00.real.dot(&expected_1_00.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_cos_pi_over_12() {
    let angle = f64::consts::PI / 12_f64;
    let expected = f64::sqrt(2_f64 + f64::sqrt(3_f64)) / 2_f64;
    let result = f64::cos(angle);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}

#[test]
fn test_sin_pi_over_12() {
    let angle = f64::consts::PI / 12_f64;
    let expected = f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64;
    let result = f64::sin(angle);

    assert_ulps_eq!(result, expected, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
}
