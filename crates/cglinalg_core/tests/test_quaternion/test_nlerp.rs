use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Normed,
    Quaternion,
    Vector3,
};

use core::f64;

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation1() {
    let q0 = Quaternion::new(0_f64, 0_f64, 0_f64, 0_f64);
    let q1 = Quaternion::new(1_f64, 1_f64, 1_f64, 1_f64);

    let expected_0_50 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);
    let expected_0_25 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);
    let expected_0_75 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);
    let expected_1_00 = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);

    assert!(!q0.nlerp(&q1, 0.0_f64).is_finite());
    assert_eq!(q0.nlerp(&q1, 1.0_f64), expected_1_00);
    assert_eq!(q0.nlerp(&q1, 0.5_f64), expected_0_50);
    assert_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25);
    assert_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation2() {
    let q0 = Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 0_f64));
    let q1 = Quaternion::from_parts(5_f64, Vector3::new(1_f64, 1_f64, 3_f64));

    let expected_0_00 = Quaternion::new(1.0_f64, 1.0_f64, 1.0_f64, 0.0_f64)  / f64::sqrt(3.0_f64);
    let expected_1_00 = Quaternion::new(5.0_f64, 1.0_f64, 1.0_f64, 3.0_f64)  / f64::sqrt(36.0_f64);
    let expected_0_50 = Quaternion::new(3.0_f64, 1.0_f64, 1.0_f64, 1.5_f64)  / f64::sqrt(13.25_f64);
    let expected_0_25 = Quaternion::new(2.0_f64, 1.0_f64, 1.0_f64, 0.75_f64) / f64::sqrt(6.5625_f64);
    let expected_0_75 = Quaternion::new(4.0_f64, 1.0_f64, 1.0_f64, 2.25_f64) / f64::sqrt(23.0625_f64);

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation3() {
    let q0 = Quaternion::new(1_f64, 1_f64, 1_f64, 1_f64);
    let q1 = Quaternion::new(2_f64, 2_f64, 2_f64, 2_f64);
    let expected = Quaternion::new(0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64);

    assert_eq!(q0.nlerp(&q1, 0.0_f64), expected);
    assert_eq!(q0.nlerp(&q1, 1.0_f64), expected);
    assert_eq!(q0.nlerp(&q1, 0.5_f64), expected);
    assert_eq!(q0.nlerp(&q1, 0.25_f64), expected);
    assert_eq!(q0.nlerp(&q1, 0.75_f64), expected);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation4() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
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

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation5() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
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

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation6() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, 0_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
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

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation7() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, 0_f64, f64::sqrt(3_f64) / 2_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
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

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation8() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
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

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_interpolation9() {
    let q0 = Quaternion::from_parts(0_f64, Vector3::new(-1_f64 / 2_f64, f64::sqrt(3_f64) / 2_f64, 0_f64));
    let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, -1_f64, 0_f64));

    let t0 = 2_f64 * f64::sqrt(3_f64) - 3_f64;
    let t1 = 2_f64 - f64::sqrt(3_f64);
    let t2 = 1_f64 / f64::sqrt(3_f64);

    assert_eq!(t0, 0.4641016151377544_f64);
    assert_eq!(t1, 0.2679491924311228_f64);
    assert_eq!(t2, 0.5773502691896258_f64);

    let expected_0_00 = q0;
    let expected_1_00 = q1;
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

    assert_relative_eq!(q0.nlerp(&q1, 0.0_f64), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 1.0_f64), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, 0.5_f64), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t0),      expected_t0,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t1),      expected_t1,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(q0.nlerp(&q1, t2),      expected_t2,   abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
