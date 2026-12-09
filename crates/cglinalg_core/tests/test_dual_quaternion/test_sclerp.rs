use approx_cmp::{assert_relative_eq, assert_ulps_eq};
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector3,
};

use core::f64;

fn cos_pi_over_4() -> f64 { 1_f64 / f64::sqrt(2_f64) }
fn sin_pi_over_4() -> f64 { 1_f64 / f64::sqrt(2_f64) }
fn cos_pi_over_8() -> f64 { f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64 }
fn sin_pi_over_8() -> f64 { f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64 }
fn cos_pi_over_16() -> f64 { f64::sqrt(2_f64 + f64::sqrt(2_f64 + f64::sqrt(2_f64))) / 2_f64 }
fn sin_pi_over_16() -> f64 { f64::sqrt(2_f64 - f64::sqrt(2_f64 + f64::sqrt(2_f64))) / 2_f64 }
fn cos_3_pi_over_8() -> f64 { f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64 }
fn sin_3_pi_over_8() -> f64 { f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64 }
fn cos_3_pi_over_16() -> f64 { f64::sqrt(2_f64 + f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64 }
fn sin_3_pi_over_16() -> f64 { f64::sqrt(2_f64 - f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64 }
fn cos_5_pi_over_16() -> f64 { f64::sqrt(2_f64 - f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64 }
fn sin_5_pi_over_16() -> f64 { f64::sqrt(2_f64 + f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64 }

#[rustfmt::skip]
#[test]
fn test_sclerp_screw_interpolation1() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(8_f64))),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), 1_f64 / f64::sqrt(2_f64), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_50 = {
        let qq_0_50_rs =  cos_pi_over_8();
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  sin_pi_over_8();
        let qq_0_50_ds = -sin_pi_over_8() / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz =  cos_pi_over_8() / 4_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  cos_pi_over_16();
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  sin_pi_over_16();
        let qq_0_25_ds = -sin_pi_over_16() / 8_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz =  cos_pi_over_16() / 8_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  cos_3_pi_over_16();
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  sin_3_pi_over_16();
        let qq_0_75_ds = -3_f64 * sin_3_pi_over_16() / 8_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz =  3_f64 * cos_3_pi_over_16() / 8_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_ulps_eq!(qq0.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual),                     0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual),                     0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_screw_interpolation2() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 0_f64,  1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(8_f64))),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), 1_f64 / f64::sqrt(2_f64), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_50 = {
        let qq_0_50_rs =  cos_pi_over_8();
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  sin_pi_over_8();
        let qq_0_50_ds = -sin_pi_over_8() / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz = -f64::sqrt(34_f64 - 23_f64 * f64::sqrt(2_f64)) / 8_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  cos_pi_over_16();
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  sin_pi_over_16();
        let qq_0_25_ds = -sin_pi_over_16() / 8_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz = -f64::sqrt(130_f64 - f64::sqrt(8450_f64 + 5729_f64 * f64::sqrt(2_f64))) / 16_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  cos_3_pi_over_16();
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  sin_3_pi_over_16();
        let qq_0_75_ds = -3_f64 * sin_3_pi_over_16() / 8_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz = -f64::sqrt(146_f64 - f64::sqrt(10658_f64 + 4559_f64 * f64::sqrt(2_f64))) / 16_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_ulps_eq!(qq0.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(
        qq1.real.dot(&qq1.dual),
        -1_f64 / 2_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_50.real.dot(&expected_0_50.dual),
        -(2_f64 - f64::sqrt(2_f64)) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_25.real.dot(&expected_0_25.dual),
        -(2_f64 - f64::sqrt(2_f64 + f64::sqrt(2_f64))) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_75.real.dot(&expected_0_75.dual),
        -(2_f64 - f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_screw_interpolation3() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, 1_f64 / f64::sqrt(8_f64), 0_f64)),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), 1_f64 / f64::sqrt(2_f64), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_50 = {
        let qq_0_50_rs =  cos_pi_over_8();
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  sin_pi_over_8();
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -sin_pi_over_8() / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy =  cos_pi_over_8() / 4_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  cos_pi_over_16();
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  sin_pi_over_16();
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -sin_pi_over_16() / 8_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy =  cos_pi_over_16() / 8_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  cos_3_pi_over_16();
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  sin_3_pi_over_16();
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * sin_3_pi_over_16() / 8_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy =  3_f64 * cos_3_pi_over_16() / 8_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_ulps_eq!(qq0.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual),                     0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual),                     0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_screw_interpolation4() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64,  1_f64 / f64::sqrt(2_f64), 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, -1_f64 / f64::sqrt(8_f64), 0_f64)),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), 1_f64 / f64::sqrt(2_f64), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

     let expected_0_50 = {
        let qq_0_50_rs =  cos_pi_over_8();
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  sin_pi_over_8();
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -sin_pi_over_8() / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy = -f64::sqrt(34_f64 - 23_f64 * f64::sqrt(2_f64)) / 8_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  cos_pi_over_16();
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  sin_pi_over_16();
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -sin_pi_over_16() / 8_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy = -f64::sqrt(130_f64 - f64::sqrt(8450_f64 + 5729_f64 * f64::sqrt(2_f64))) / 16_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  cos_3_pi_over_16();
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  sin_3_pi_over_16();
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * sin_3_pi_over_16() / 8_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy = -f64::sqrt(146_f64 - f64::sqrt(10658_f64 + 4559_f64 * f64::sqrt(2_f64))) / 16_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_ulps_eq!(qq0.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(
        qq1.real.dot(&qq1.dual),
        -1_f64 / 2_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_50.real.dot(&expected_0_50.dual),
        -(2_f64 - f64::sqrt(2_f64)) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_25.real.dot(&expected_0_25.dual),
        -(2_f64 - f64::sqrt(2_f64 + f64::sqrt(2_f64))) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_75.real.dot(&expected_0_75.dual),
        -(2_f64 - f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_screw_interpolation5() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(1_f64 / f64::sqrt(8_f64), 0_f64, 0_f64)),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), 1_f64 / f64::sqrt(2_f64), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_50 = {
        let qq_0_50_rs =  cos_pi_over_8();
        let qq_0_50_rx =  sin_pi_over_8();
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -sin_pi_over_8() / 4_f64;
        let qq_0_50_dx =  cos_pi_over_8() / 4_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  cos_pi_over_16();
        let qq_0_25_rx =  sin_pi_over_16();
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -sin_pi_over_16() / 8_f64;
        let qq_0_25_dx =  cos_pi_over_16() / 8_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  cos_3_pi_over_16();
        let qq_0_75_rx =  sin_3_pi_over_16();
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * sin_3_pi_over_16() / 8_f64;
        let qq_0_75_dx =  3_f64 * cos_3_pi_over_16() / 8_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_ulps_eq!(qq0.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual),                     0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real.dot(&qq1.dual),                     0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real.dot(&expected_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real.dot(&expected_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real.dot(&expected_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_sclerp_screw_interpolation6() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(-1_f64 / f64::sqrt(8_f64), 0_f64, 0_f64)),
    );

    assert!(qq0.real.dot(&qq1.real) > 0_f64);
    assert_ulps_eq!(qq0.real.dot(&qq1.real), 1_f64 / f64::sqrt(2_f64), abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    let expected_0_50 = {
        let qq_0_50_rs =  cos_pi_over_8();
        let qq_0_50_rx =  sin_pi_over_8();
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -sin_pi_over_8() / 4_f64;
        let qq_0_50_dx = -f64::sqrt(34_f64 - 23_f64 * f64::sqrt(2_f64)) / 8_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  cos_pi_over_16();
        let qq_0_25_rx =  sin_pi_over_16();
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -sin_pi_over_16() / 8_f64;
        let qq_0_25_dx = -f64::sqrt(130_f64 - f64::sqrt(8450_f64 + 5729_f64 * f64::sqrt(2_f64))) / 16_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  cos_3_pi_over_16();
        let qq_0_75_rx =  sin_3_pi_over_16();
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * sin_3_pi_over_16() / 8_f64;
        let qq_0_75_dx = -f64::sqrt(146_f64 - f64::sqrt(10658_f64 + 4559_f64 * f64::sqrt(2_f64))) / 16_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_ulps_eq!(qq0.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(qq1.real_norm(),           1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_50.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_25.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(expected_0_75.real_norm(), 1_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);

    assert_ulps_eq!(qq0.real.dot(&qq0.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    assert_ulps_eq!(
        qq1.real.dot(&qq1.dual),
        -1_f64 / 2_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_50.real.dot(&expected_0_50.dual),
        -(2_f64 - f64::sqrt(2_f64)) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_25.real.dot(&expected_0_25.dual),
        -(2_f64 - f64::sqrt(2_f64 + f64::sqrt(2_f64))) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );
    assert_ulps_eq!(
        expected_0_75.real.dot(&expected_0_75.dual),
        -(2_f64 - f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 4_f64,
        abs_diff_all <= 1e-10,
        ulps_all <= 4_u64,
    );

    assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
