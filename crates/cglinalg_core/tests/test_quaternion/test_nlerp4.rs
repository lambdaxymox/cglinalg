use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_01() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_02() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_03() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_04() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_05() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_06() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_07() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_08() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_09() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), 0_f64, f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), 0_f64, f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_10() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), 0_f64, f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), 0_f64, f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_11() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), 0_f64, f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), 0_f64, -f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_12() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), 0_f64, -f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(4_f64 / 7_f64), 0_f64, f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_13() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), 0_f64, -f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), 0_f64, -f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_14() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(3_f64 / 7_f64), 0_f64, -f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-f64::sqrt(3_f64 / 7_f64), 0_f64, -f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_15() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), 0_f64, -f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), 0_f64, f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_16() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64, -f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), 0_f64, f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(4_f64 / 7_f64), 0_f64, -f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_17() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_18() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(3_f64 / 7_f64), f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_19() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_20() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_21() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_22() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -f64::sqrt(3_f64 / 7_f64), -f64::sqrt(4_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_23() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_quaternion4_24() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64, -f64::sqrt(3_f64) / 2_f64));

    let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));
    let expected_0_25 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(4_f64 / 7_f64), f64::sqrt(3_f64 / 7_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, f64::sqrt(4_f64 / 7_f64), -f64::sqrt(3_f64 / 7_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
