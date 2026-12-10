use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector3,
};

use core::f64;

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_01() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    
    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_02() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_03() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 8_f64),
            Vector3::new(1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_04() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 8_f64),
            Vector3::new(1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_05() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(-1_f64 / f64::sqrt(8_f64), -1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(9_f64 / 32_f64), -f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(1_f64 / 32_f64), -f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_06() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(-1_f64 / f64::sqrt(8_f64), -1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(1_f64 / 32_f64), -f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(9_f64 / 32_f64), -f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_07() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 8_f64),
            Vector3::new(-1_f64 / f64::sqrt(8_f64), -1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(9_f64 / 32_f64), -1_f64 / f64::sqrt(32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(1_f64 / 32_f64), -f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_08() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 8_f64),
            Vector3::new(-1_f64 / f64::sqrt(8_f64), -1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(1_f64 / 32_f64), -f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(9_f64 / 32_f64), -1_f64 / f64::sqrt(32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_09() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            0_f64,
            Vector3::new(f64::sqrt(1_f64 / 8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_10() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            0_f64,
            Vector3::new(f64::sqrt(1_f64 / 8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_11() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            0_f64,
            Vector3::new(1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_12() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            0_f64,
            Vector3::new(1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            -f64::sqrt(4_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_13() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(-1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_14() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(-1_f64 / f64::sqrt(8_f64), 1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(1_f64 / 32_f64), f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(-f64::sqrt(9_f64 / 32_f64), f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_15() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(1_f64 / f64::sqrt(8_f64), -1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), -f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), -f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_dual_quaternion1_16() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
        ),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            1_f64 / f64::sqrt(2_f64),
            Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        ),
    );

    let expected_0_00 = qq0;
    let expected_1_00 = qq1;
    let expected_0_50 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(4_f64 / 8_f64),
            Vector3::new(1_f64 / f64::sqrt(8_f64), -1_f64 / f64::sqrt(8_f64), 0_f64),
        ),
    );
    let expected_0_25 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(1_f64 / 32_f64), -f64::sqrt(9_f64 / 32_f64), 0_f64),
        ),
    );
    let expected_0_75 = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_parts(
            f64::sqrt(16_f64 / 32_f64),
            Vector3::new(f64::sqrt(9_f64 / 32_f64), -f64::sqrt(1_f64 / 32_f64), 0_f64),
        ),
    );

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
