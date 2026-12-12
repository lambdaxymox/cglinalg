use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector3,
};

use core::f64;

#[rustfmt::skip]
#[test]
fn test_nlerp_screw_interpolation1() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(8_f64))),
    );

    let expected_0_50 = {
        let qq_0_50_rs =  f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_ds = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  f64::sqrt((77_f64 + 3_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_25_ds = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  f64::sqrt((37_f64 + 27_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_75_ds = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_screw_interpolation2() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 0_f64,  1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(8_f64))),
    );

    let expected_0_50 = {
        let qq_0_50_rs =  f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_ds = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  f64::sqrt((77_f64 + 3_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_25_ds = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  f64::sqrt((37_f64 + 27_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_75_ds = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_screw_interpolation3() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, 1_f64 / f64::sqrt(8_f64), 0_f64)),
    );

    let expected_0_50 = {
        let qq_0_50_rs =  f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  f64::sqrt((77_f64 + 3_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  f64::sqrt((37_f64 + 27_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_screw_interpolation4() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64,  1_f64 / f64::sqrt(2_f64), 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(0_f64, -1_f64 / f64::sqrt(8_f64), 0_f64)),
    );

    let expected_0_50 = {
        let qq_0_50_rs =  f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rx =  0_f64;
        let qq_0_50_ry =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dx =  0_f64;
        let qq_0_50_dy = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  f64::sqrt((77_f64 + 3_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_25_rx =  0_f64;
        let qq_0_25_ry =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dx =  0_f64;
        let qq_0_25_dy = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  f64::sqrt((37_f64 + 27_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_75_rx =  0_f64;
        let qq_0_75_ry =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dx =  0_f64;
        let qq_0_75_dy = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_screw_interpolation5() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(1_f64 / f64::sqrt(8_f64), 0_f64, 0_f64)),
    );

    let expected_0_50 = {
        let qq_0_50_rs =  f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rx =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dx =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  f64::sqrt((77_f64 + 3_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_25_rx =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dx =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  f64::sqrt((37_f64 + 27_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_75_rx =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dx =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_nlerp_screw_interpolation6() {
    let qq0 = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 0_f64)),
    );
    let qq1 = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_f64 / f64::sqrt(2_f64), Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64)),
        Quaternion::from_parts(-1_f64 / f64::sqrt(8_f64), Vector3::new(-1_f64 / f64::sqrt(8_f64), 0_f64, 0_f64)),
    );

    let expected_0_50 = {
        let qq_0_50_rs =  f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_rx =  f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
        let qq_0_50_ry =  0_f64;
        let qq_0_50_rz =  0_f64;
        let qq_0_50_ds = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dx = -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 4_f64;
        let qq_0_50_dy =  0_f64;
        let qq_0_50_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
            Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
        )
    };
    let expected_0_25 = {
        let qq_0_25_rs =  f64::sqrt((77_f64 + 3_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_25_rx =  f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_25_ry =  0_f64;
        let qq_0_25_rz =  0_f64;
        let qq_0_25_ds = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dx = -f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_25_dy =  0_f64;
        let qq_0_25_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
            Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
        )
    };
    let expected_0_75 = {
        let qq_0_75_rs =  f64::sqrt((37_f64 + 27_f64 / f64::sqrt(2_f64)) / 82_f64);
        let qq_0_75_rx =  3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 2_f64;
        let qq_0_75_ry =  0_f64;
        let qq_0_75_rz =  0_f64;
        let qq_0_75_ds = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dx = -3_f64 * f64::sqrt((20_f64 - 6_f64 * f64::sqrt(2_f64)) / 82_f64) / 4_f64;
        let qq_0_75_dy =  0_f64;
        let qq_0_75_dz =  0_f64;

        DualQuaternion::from_parts(
            Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
            Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
        )
    };

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
