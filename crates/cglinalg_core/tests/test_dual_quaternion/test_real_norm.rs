use cglinalg_core::{
    DualQuaternion,
    Quaternion,
};

use approx_cmp::assert_relative_eq;

#[test]
fn test_dual_quaternion_real_norm1() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(-8_f64, -27_f64, 59_f64, 51_f64),
        Quaternion::new(51_f64, 98_f64, -71_f64, 99_f64),
    );
    let expected = 82.91561976_f64;
    let result = qq.real_norm();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
}

#[test]
fn test_dual_quaternion_real_norm2() {
    let c = 1_f64 / f64::sqrt(3_f64);
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_rs * c).real_norm(), c);
    assert_eq!((unit_rx * c).real_norm(), c);
    assert_eq!((unit_ry * c).real_norm(), c);
    assert_eq!((unit_rz * c).real_norm(), c);

    assert_eq!((unit_ds * c).real_norm(), 0_f64);
    assert_eq!((unit_dx * c).real_norm(), 0_f64);
    assert_eq!((unit_dy * c).real_norm(), 0_f64);
    assert_eq!((unit_dz * c).real_norm(), 0_f64);

    assert_eq!((c * unit_rs).real_norm(), c);
    assert_eq!((c * unit_rx).real_norm(), c);
    assert_eq!((c * unit_ry).real_norm(), c);
    assert_eq!((c * unit_rz).real_norm(), c);

    assert_eq!((c * unit_ds).real_norm(), 0_f64);
    assert_eq!((c * unit_dx).real_norm(), 0_f64);
    assert_eq!((c * unit_dy).real_norm(), 0_f64);
    assert_eq!((c * unit_dz).real_norm(), 0_f64);
}

#[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm3() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_rs) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rx) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_ry) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rz) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_rs) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rx) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_ry) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rz) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_rs) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rx) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_ry) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rz) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_rs) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rx) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_ry) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rz) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_rs)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rx)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_ry)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rz)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_rs)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rx)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_ry)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rz)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_rs)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rx)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_ry)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rz)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_rs)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rx)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_ry)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rz)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

#[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm4() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

#[test]
fn test_dual_quaternion_real_norm5() {
    let c = 1_f64 / f64::sqrt(3_f64);
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    // dual quaternion * constant
    assert_eq!(((unit_ds + unit_ds) * c).real_norm(), 0_f64);
    assert_eq!(((unit_ds + unit_dx) * c).real_norm(), 0_f64);
    assert_eq!(((unit_ds + unit_dy) * c).real_norm(), 0_f64);
    assert_eq!(((unit_ds + unit_dz) * c).real_norm(), 0_f64);

    assert_eq!(((unit_dx + unit_ds) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dx + unit_dx) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dx + unit_dy) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dx + unit_dz) * c).real_norm(), 0_f64);

    assert_eq!(((unit_dy + unit_ds) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dy + unit_dx) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dy + unit_dy) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dy + unit_dz) * c).real_norm(), 0_f64);

    assert_eq!(((unit_dz + unit_ds) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dz + unit_dx) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dz + unit_dy) * c).real_norm(), 0_f64);
    assert_eq!(((unit_dz + unit_dz) * c).real_norm(), 0_f64);

    // constant * dual quaternion
    assert_eq!((c * (unit_ds + unit_ds)).real_norm(), 0_f64);
    assert_eq!((c * (unit_ds + unit_dx)).real_norm(), 0_f64);
    assert_eq!((c * (unit_ds + unit_dy)).real_norm(), 0_f64);
    assert_eq!((c * (unit_ds + unit_dz)).real_norm(), 0_f64);

    assert_eq!((c * (unit_dx + unit_ds)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dx + unit_dx)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dx + unit_dy)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dx + unit_dz)).real_norm(), 0_f64);

    assert_eq!((c * (unit_dy + unit_ds)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dy + unit_dx)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dy + unit_dy)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dy + unit_dz)).real_norm(), 0_f64);

    assert_eq!((c * (unit_dz + unit_ds)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dz + unit_dx)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dz + unit_dy)).real_norm(), 0_f64);
    assert_eq!((c * (unit_dz + unit_dz)).real_norm(), 0_f64);
}

#[test]
fn test_dual_quaternion_unit_real_real_norm_squared() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_eq!(unit_rs.real_norm_squared(), 1_f64);
    assert_eq!(unit_rx.real_norm_squared(), 1_f64);
    assert_eq!(unit_ry.real_norm_squared(), 1_f64);
    assert_eq!(unit_rz.real_norm_squared(), 1_f64);
}

#[test]
fn test_dual_quaternion_unit_dual_real_norm_squared() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!(unit_ds.real_norm_squared(), 0_f64);
    assert_eq!(unit_dx.real_norm_squared(), 0_f64);
    assert_eq!(unit_dy.real_norm_squared(), 0_f64);
    assert_eq!(unit_dz.real_norm_squared(), 0_f64);
}

#[test]
fn test_dual_quaternion_unit_real_plus_unit_real_real_norm_squared() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_eq!((unit_rs + unit_rs).real_norm_squared(), 4_f64);
    assert_eq!((unit_rs + unit_rx).real_norm_squared(), 2_f64);
    assert_eq!((unit_rs + unit_ry).real_norm_squared(), 2_f64);
    assert_eq!((unit_rs + unit_rz).real_norm_squared(), 2_f64);

    assert_eq!((unit_rx + unit_rs).real_norm_squared(), 2_f64);
    assert_eq!((unit_rx + unit_rx).real_norm_squared(), 4_f64);
    assert_eq!((unit_rx + unit_ry).real_norm_squared(), 2_f64);
    assert_eq!((unit_rx + unit_rz).real_norm_squared(), 2_f64);

    assert_eq!((unit_ry + unit_rs).real_norm_squared(), 2_f64);
    assert_eq!((unit_ry + unit_rx).real_norm_squared(), 2_f64);
    assert_eq!((unit_ry + unit_ry).real_norm_squared(), 4_f64);
    assert_eq!((unit_ry + unit_rz).real_norm_squared(), 2_f64);

    assert_eq!((unit_rz + unit_rs).real_norm_squared(), 2_f64);
    assert_eq!((unit_rz + unit_rx).real_norm_squared(), 2_f64);
    assert_eq!((unit_rz + unit_ry).real_norm_squared(), 2_f64);
    assert_eq!((unit_rz + unit_rz).real_norm_squared(), 4_f64);
}

#[test]
fn test_dual_quaternion_unit_real_plus_unit_dual_real_norm_squared() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_rs + unit_ds).real_norm_squared(), 1_f64);
    assert_eq!((unit_rs + unit_dx).real_norm_squared(), 1_f64);
    assert_eq!((unit_rs + unit_dy).real_norm_squared(), 1_f64);
    assert_eq!((unit_rs + unit_dz).real_norm_squared(), 1_f64);

    assert_eq!((unit_rx + unit_ds).real_norm_squared(), 1_f64);
    assert_eq!((unit_rx + unit_dx).real_norm_squared(), 1_f64);
    assert_eq!((unit_rx + unit_dy).real_norm_squared(), 1_f64);
    assert_eq!((unit_rx + unit_dz).real_norm_squared(), 1_f64);

    assert_eq!((unit_ry + unit_ds).real_norm_squared(), 1_f64);
    assert_eq!((unit_ry + unit_dx).real_norm_squared(), 1_f64);
    assert_eq!((unit_ry + unit_dy).real_norm_squared(), 1_f64);
    assert_eq!((unit_ry + unit_dz).real_norm_squared(), 1_f64);

    assert_eq!((unit_rz + unit_ds).real_norm_squared(), 1_f64);
    assert_eq!((unit_rz + unit_dx).real_norm_squared(), 1_f64);
    assert_eq!((unit_rz + unit_dy).real_norm_squared(), 1_f64);
    assert_eq!((unit_rz + unit_dz).real_norm_squared(), 1_f64);
}

#[test]
fn test_dual_quaternion_unit_dual_plus_unit_real_real_norm_squared() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_ds + unit_rs).real_norm_squared(), 1_f64);
    assert_eq!((unit_ds + unit_rx).real_norm_squared(), 1_f64);
    assert_eq!((unit_ds + unit_ry).real_norm_squared(), 1_f64);
    assert_eq!((unit_ds + unit_rz).real_norm_squared(), 1_f64);

    assert_eq!((unit_dx + unit_rs).real_norm_squared(), 1_f64);
    assert_eq!((unit_dx + unit_rx).real_norm_squared(), 1_f64);
    assert_eq!((unit_dx + unit_ry).real_norm_squared(), 1_f64);
    assert_eq!((unit_dx + unit_rz).real_norm_squared(), 1_f64);

    assert_eq!((unit_dy + unit_rs).real_norm_squared(), 1_f64);
    assert_eq!((unit_dy + unit_rx).real_norm_squared(), 1_f64);
    assert_eq!((unit_dy + unit_ry).real_norm_squared(), 1_f64);
    assert_eq!((unit_dy + unit_rz).real_norm_squared(), 1_f64);

    assert_eq!((unit_dz + unit_rs).real_norm_squared(), 1_f64);
    assert_eq!((unit_dz + unit_rx).real_norm_squared(), 1_f64);
    assert_eq!((unit_dz + unit_ry).real_norm_squared(), 1_f64);
    assert_eq!((unit_dz + unit_rz).real_norm_squared(), 1_f64);
}

#[test]
fn test_dual_quaternion_unit_dual_plus_unit_dual_real_norm_squared() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_ds + unit_ds).real_norm_squared(), 0_f64);
    assert_eq!((unit_ds + unit_dx).real_norm_squared(), 0_f64);
    assert_eq!((unit_ds + unit_dy).real_norm_squared(), 0_f64);
    assert_eq!((unit_ds + unit_dz).real_norm_squared(), 0_f64);

    assert_eq!((unit_dx + unit_ds).real_norm_squared(), 0_f64);
    assert_eq!((unit_dx + unit_dx).real_norm_squared(), 0_f64);
    assert_eq!((unit_dx + unit_dy).real_norm_squared(), 0_f64);
    assert_eq!((unit_dx + unit_dz).real_norm_squared(), 0_f64);

    assert_eq!((unit_dy + unit_ds).real_norm_squared(), 0_f64);
    assert_eq!((unit_dy + unit_dx).real_norm_squared(), 0_f64);
    assert_eq!((unit_dy + unit_dy).real_norm_squared(), 0_f64);
    assert_eq!((unit_dy + unit_dz).real_norm_squared(), 0_f64);

    assert_eq!((unit_dz + unit_ds).real_norm_squared(), 0_f64);
    assert_eq!((unit_dz + unit_dx).real_norm_squared(), 0_f64);
    assert_eq!((unit_dz + unit_dy).real_norm_squared(), 0_f64);
    assert_eq!((unit_dz + unit_dz).real_norm_squared(), 0_f64);
}

#[test]
fn test_dual_quaternion_real_norm_squared1() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(-8_i32, -27_i32, 59_i32, 51_i32),
        Quaternion::new(51_i32, 98_i32, -71_i32, 99_i32),
    );
    let expected = 6875_i32;
    let result = qq.real_norm_squared();

    assert_eq!(result, expected);
}

#[test]
fn test_dual_quaternion_real_norm_squared2() {
    let c = 1_f64 / f64::sqrt(3_f64);
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_rs * c).real_norm_squared(), c * c);
    assert_eq!((unit_rx * c).real_norm_squared(), c * c);
    assert_eq!((unit_ry * c).real_norm_squared(), c * c);
    assert_eq!((unit_rz * c).real_norm_squared(), c * c);

    assert_eq!((unit_ds * c).real_norm_squared(), 0_f64);
    assert_eq!((unit_dx * c).real_norm_squared(), 0_f64);
    assert_eq!((unit_dy * c).real_norm_squared(), 0_f64);
    assert_eq!((unit_dz * c).real_norm_squared(), 0_f64);

    assert_eq!((c * unit_rs).real_norm_squared(), c * c);
    assert_eq!((c * unit_rx).real_norm_squared(), c * c);
    assert_eq!((c * unit_ry).real_norm_squared(), c * c);
    assert_eq!((c * unit_rz).real_norm_squared(), c * c);

    assert_eq!((c * unit_ds).real_norm_squared(), 0_f64);
    assert_eq!((c * unit_dx).real_norm_squared(), 0_f64);
    assert_eq!((c * unit_dy).real_norm_squared(), 0_f64);
    assert_eq!((c * unit_dz).real_norm_squared(), 0_f64);
}

#[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm_squared3() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_rs) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rx) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_ry) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rz) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_rs) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rx) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_ry) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rz) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_rs) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rx) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_ry) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rz) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_rs) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rx) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_ry) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rz) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_rs)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rx)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_ry)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rz)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_rs)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rx)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_ry)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rz)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_rs)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rx)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_ry)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rz)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_rs)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rx)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_ry)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rz)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

#[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm_squared4() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

#[test]
fn test_dual_quaternion_real_norm_squared5() {
    let c = 1_f64 / f64::sqrt(3_f64);
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    // dual quaternion * constant
    assert_eq!(((unit_ds + unit_ds) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_ds + unit_dx) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_ds + unit_dy) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_ds + unit_dz) * c).real_norm_squared(), 0_f64);

    assert_eq!(((unit_dx + unit_ds) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dx + unit_dx) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dx + unit_dy) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dx + unit_dz) * c).real_norm_squared(), 0_f64);

    assert_eq!(((unit_dy + unit_ds) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dy + unit_dx) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dy + unit_dy) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dy + unit_dz) * c).real_norm_squared(), 0_f64);

    assert_eq!(((unit_dz + unit_ds) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dz + unit_dx) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dz + unit_dy) * c).real_norm_squared(), 0_f64);
    assert_eq!(((unit_dz + unit_dz) * c).real_norm_squared(), 0_f64);

    // constant * dual quaternion
    assert_eq!((c * (unit_ds + unit_ds)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_ds + unit_dx)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_ds + unit_dy)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_ds + unit_dz)).real_norm_squared(), 0_f64);

    assert_eq!((c * (unit_dx + unit_ds)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dx + unit_dx)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dx + unit_dy)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dx + unit_dz)).real_norm_squared(), 0_f64);

    assert_eq!((c * (unit_dy + unit_ds)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dy + unit_dx)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dy + unit_dy)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dy + unit_dz)).real_norm_squared(), 0_f64);

    assert_eq!((c * (unit_dz + unit_ds)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dz + unit_dx)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dz + unit_dy)).real_norm_squared(), 0_f64);
    assert_eq!((c * (unit_dz + unit_dz)).real_norm_squared(), 0_f64);
}
