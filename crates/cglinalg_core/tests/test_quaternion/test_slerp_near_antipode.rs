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
fn test_slerp_near_antipode1() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64 + epsilon, 1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, -1_f64));

        assert!(q0.dot(&q1) < 0_f64);
        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(q0, -q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_slerp_near_antipode2() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64 - epsilon,  1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64,           -1_f64));

        assert!(q0.dot(&q1) < 0_f64);
        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(q0, -q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_slerp_near_antipode3() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 + epsilon, 0_f64,  1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           0_f64, -1_f64));

        assert!(q0.dot(&q1) < 0_f64);
        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(q0, -q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_slerp_near_antipode4() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 - epsilon, 0_f64,  1_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           0_f64, -1_f64));

        assert!(q0.dot(&q1) < 0_f64);
        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(q0, -q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_slerp_near_antipode5() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 + epsilon,  1_f64, 0_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           -1_f64, 0_f64));

        assert!(q0.dot(&q1) < 0_f64);
        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(q0, -q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_slerp_near_antipode6() {
    let epsilons = [<f64>::EPSILON, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4];
    for epsilon in epsilons.iter() {
        let q0 = Quaternion::from_parts(0_f64, Vector3::new(0_f64 - epsilon,  1_f64, 0_f64));
        let q1 = Quaternion::from_parts(0_f64, Vector3::new(0_f64,           -1_f64, 0_f64));

        assert!(q0.dot(&q1) < 0_f64);
        assert_ulps_eq!(q0.dot(&q1), -1_f64, abs_diff_all <= epsilon, ulps_all <= 4_u64);
        assert_ulps_eq!(q0, -q1, abs_diff_all <= epsilon, ulps_all <= 4_u64);

        assert_relative_eq!(q0.slerp(&q1, 0.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 1.0_f64),  -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.50_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.25_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
        assert_relative_eq!(q0.slerp(&q1, 0.75_f64), -q1, abs_diff_all <= epsilon, relative_all <= <f64>::EPSILON);
    }
}
