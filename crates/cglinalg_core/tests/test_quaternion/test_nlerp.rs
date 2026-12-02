use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Normed,
    Quaternion,
    Vector3,
};

use core::f64;

#[test]
fn test_nlerp_interpolation1() {
    let q1 = Quaternion::new(0_f64, 0_f64, 0_f64, 0_f64);
    let q2 = Quaternion::new(1_f64, 1_f64, 1_f64, 1_f64);

    let expected_0_50 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);
    let expected_0_25 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);
    let expected_0_75 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);
    let expected_1_00 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);

    assert!(!q1.nlerp(&q2, 0.0_f64).is_finite());
    assert_eq!(q1.nlerp(&q2, 1.0_f64), expected_1_00);
    assert_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50);
    assert_eq!(q1.nlerp(&q2, 0.25_f64), expected_0_25);
    assert_eq!(q1.nlerp(&q2, 0.75_f64), expected_0_75);
}

#[test]
fn test_nlerp_interpolation2() {
    let q1 = Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 0_f64));
    let q2 = Quaternion::from_parts(5_f64, Vector3::new(1_f64, 1_f64, 3_f64));

    let expected_0_00 = Quaternion::new(1.0_f64, 1.0_f64, 1.0_f64, 0.0_f64)  / f64::sqrt(3.0_f64);
    let expected_1_00 = Quaternion::new(5.0_f64, 1.0_f64, 1.0_f64, 3.0_f64)  / f64::sqrt(36.0_f64);
    let expected_0_50 = Quaternion::new(3.0_f64, 1.0_f64, 1.0_f64, 1.5_f64)  / f64::sqrt(13.25_f64);
    let expected_0_25 = Quaternion::new(2.0_f64, 1.0_f64, 1.0_f64, 0.75_f64) / f64::sqrt(6.5625_f64);
    let expected_0_75 = Quaternion::new(4.0_f64, 1.0_f64, 1.0_f64, 2.25_f64) / f64::sqrt(23.0625_f64);

    assert_relative_eq!(q1.nlerp(&q2, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_interpolation3() {
    let q1 = Quaternion::new(1_f64, 1_f64, 1_f64, 1_f64);
    let q2 = Quaternion::new(2_f64, 2_f64, 2_f64, 2_f64);
    let expected = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);

    assert_eq!(q1.nlerp(&q2, 0.0_f64), expected);
    assert_eq!(q1.nlerp(&q2, 1.0_f64), expected);
    assert_eq!(q1.nlerp(&q2, 0.5_f64), expected);
    assert_eq!(q1.nlerp(&q2, 0.25_f64), expected);
    assert_eq!(q1.nlerp(&q2, 0.75_f64), expected);
}

#[test]
fn test_nlerp_interpolation4() {
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64,         -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q1;
    let expected_1_00 = q2;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    );
    let expected_t0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));
    let expected_t1 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    let expected_t2 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );

    assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_interpolation5() {
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64));
    let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,  0_f64,         -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q1;
    let expected_1_00 = q2;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    );
    let expected_t0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));
    let expected_t1 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    let expected_t2 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );

    assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_interpolation6() {
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));
    let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,         0_f64, -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q1;
    let expected_1_00 = q2;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), 0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    );
    let expected_t0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let expected_t1 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
    );
    let expected_t2 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );

    assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_interpolation7() {
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64,  f64::sqrt(3_f64) / 2_f64));
    let q2 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64,         0_f64, -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q1;
    let expected_1_00 = q2;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), 0_f64, -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64),
    );
    let expected_t0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let expected_t1 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
    );
    let expected_t2 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );

    assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_interpolation8() {
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,         -1_f64,                    0_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q1;
    let expected_1_00 = q2;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    );
    let expected_t0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));
    let expected_t1 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_t2 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_interpolation9() {
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64,  f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q2 = Quaternion::from_parts(0_f64, Vector3::new( 0_f64,         -1_f64,                    0_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q1;
    let expected_1_00 = q2;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / (2_f64 * f64::sqrt(2_f64 - f64::sqrt(3_f64))), -f64::sqrt(2_f64 - f64::sqrt(3_f64)) / 2_f64, 0_f64),
    );
    let expected_t0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));
    let expected_t1 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_t2 = Quaternion::from_parts(
        0_f64,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.nlerp(&q2, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled01() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(f64::sqrt(1_f64 / 6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled02() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64),  1_f64 / f64::sqrt(6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled03() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled04() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64),  f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled05() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -1_f64 / f64::sqrt(6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled06() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -1_f64 / f64::sqrt(6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled07() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled08() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64),  -f64::sqrt(1_f64 / 6_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled09() {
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
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(1_f64 / 2_f64),  f64::sqrt(1_f64 / 2_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled10() {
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
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(1_f64 / 2_f64),  f64::sqrt(1_f64 / 2_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled11() {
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
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(1_f64 / 2_f64),  f64::sqrt(1_f64 / 2_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled12() {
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
    assert!(q0.dot(&q1) < 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(1_f64 / 2_f64),  f64::sqrt(1_f64 / 2_f64),  0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled13() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled14() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled15() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion_scaled16() {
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
    assert!(q0.dot(&q1) > 0_f64);

    assert_relative_eq!(q0.norm(), scale_q0, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q1.norm(), scale_q1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  unit_q0,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  unit_q1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_01() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_02() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_03() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_04() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_05() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_06() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_07() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -1_f64 / f64::sqrt(26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_08() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), -1_f64 / f64::sqrt(26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_09() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(1_f64 / 2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_10() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(f64::sqrt(1_f64 / 2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_11() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_12() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_13() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_14() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_15() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion1_16() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64), 0_f64),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64), 0_f64),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64), 0_f64),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_01() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), 0_f64, f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), 0_f64, f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_02() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), 0_f64, f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), 0_f64, f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_03() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), 0_f64, f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), 0_f64, f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_04() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), 0_f64, f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), 0_f64, f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_05() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), 0_f64, -f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), 0_f64, -f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_06() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), 0_f64, -f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), 0_f64, -f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_07() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), 0_f64, -f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), 0_f64, -f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_08() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), 0_f64, -f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), 0_f64, -f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_09() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), 0_f64, f64::sqrt(1_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), 0_f64, f64::sqrt(9_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_10() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), 0_f64, f64::sqrt(9_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), 0_f64, f64::sqrt(1_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_11() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), 0_f64, f64::sqrt(1_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), 0_f64, f64::sqrt(9_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_12() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(1_f64 / 14_f64), 0_f64, f64::sqrt(9_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(f64::sqrt(9_f64 / 14_f64), 0_f64, f64::sqrt(1_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_13() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), 0_f64, f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), 0_f64, f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_14() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(-1_f64 / f64::sqrt(6_f64), 0_f64, 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(1_f64 / 26_f64), 0_f64, f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(-f64::sqrt(9_f64 / 26_f64), 0_f64, f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_15() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), 0_f64, -f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), 0_f64, -f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion2_16() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(1_f64 / f64::sqrt(6_f64), 0_f64, -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(1_f64 / 26_f64), 0_f64, -f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(f64::sqrt(9_f64 / 26_f64), 0_f64, -f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_01() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 /26_f64), f64::sqrt(1_f64 /26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 /26_f64), f64::sqrt(9_f64 /26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_02() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 /26_f64), f64::sqrt(9_f64 /26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 /26_f64), f64::sqrt(1_f64 /26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_03() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_04() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_05() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_06() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_07() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_08() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        -f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_09() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64,  f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_10() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64,  f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_11() {
    let q0 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_12() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        -1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) < 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 / 14_f64), f64::sqrt(9_f64 / 14_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        -f64::sqrt(4_f64 / 14_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 14_f64), f64::sqrt(1_f64 / 14_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_13() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_14() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(6_f64), 1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(1_f64 / 26_f64), f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, -f64::sqrt(9_f64 / 26_f64), f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_15() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_quaternion3_16() {
    let q0 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        -Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );

    let q1 = Quaternion::from_parts(
        1_f64 / f64::sqrt(2_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    assert!(q0.dot(&q1) > 0_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
    let expected_0_50 = Quaternion::from_parts(
        f64::sqrt(2_f64 / 3_f64),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(6_f64), -1_f64 / f64::sqrt(6_f64)),
    );
    let expected_0_25 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(1_f64 / 26_f64), -f64::sqrt(9_f64 / 26_f64)),
    );
    let expected_0_75 = Quaternion::from_parts(
        f64::sqrt(16_f64 / 26_f64),
        Vector3::new(0_f64, f64::sqrt(9_f64 / 26_f64), -f64::sqrt(1_f64 / 26_f64)),
    );

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_near_antipode1() {
    let epsilons = [<f64>::EPSILON, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64 + epsilon,  1_f64));
        let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64,           -1_f64));

        let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64, 0_f64));

        assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);

        assert_relative_eq!(q1.nlerp(&q2, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.75_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_nlerp_near_antipode2() {
    let epsilons = [<f64>::EPSILON, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64 - epsilon,  1_f64));
        let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64,           -1_f64));

        let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

        assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);

        assert_relative_eq!(q1.nlerp(&q2, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.75_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_nlerp_near_antipode3() {
    let epsilons = [<f64>::EPSILON, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 + epsilon, 0_f64,  1_f64));
        let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           0_f64, -1_f64));

        let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

        assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);

        assert_relative_eq!(q1.nlerp(&q2, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.75_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_nlerp_near_antipode4() {
    let epsilons = [<f64>::EPSILON, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 - epsilon, 0_f64,  1_f64));
        let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           0_f64, -1_f64));

        let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

        assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);

        assert_relative_eq!(q1.nlerp(&q2, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.75_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_nlerp_near_antipode5() {
    let epsilons = [<f64>::EPSILON, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 + epsilon,  1_f64, 0_f64));
        let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           -1_f64, 0_f64));

        let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(1_f64, 0_f64, 0_f64));

        assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);

        assert_relative_eq!(q1.nlerp(&q2, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.75_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_nlerp_near_antipode6() {
    let epsilons = [<f64>::EPSILON, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 - epsilon,  1_f64, 0_f64));
        let q2 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           -1_f64, 0_f64));

        let expected_0_50 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 0_f64, 0_f64));

        assert_relative_eq!(q1.nlerp(&q2, 0.0_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 1.0_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.5_f64), expected_0_50, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);

        assert_relative_eq!(q1.nlerp(&q2, 0.25_f64), q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q1.nlerp(&q2, 0.75_f64), q2, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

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
