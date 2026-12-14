use cglinalg_core::DualQuaternion;

use approx_cmp::assert_relative_eq;

#[test]
fn test_dual_quaternion_normalize1() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_eq!(unit_rs.normalize(), unit_rs);
    assert_eq!(unit_rx.normalize(), unit_rx);
    assert_eq!(unit_ry.normalize(), unit_ry);
    assert_eq!(unit_rz.normalize(), unit_rz);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_normalize2() {
    let c = f64::sqrt(1_f64 / 2_f64);
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_relative_eq!((unit_rs + unit_rs).normalize(), unit_rs,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rs + unit_rx).normalize(), unit_rs * c + unit_rx * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rs + unit_ry).normalize(), unit_rs * c + unit_ry * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rs + unit_rz).normalize(), unit_rs * c + unit_rz * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);

    assert_relative_eq!((unit_rx + unit_rs).normalize(), unit_rx * c + unit_rs * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rx + unit_rx).normalize(), unit_rx,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rx + unit_ry).normalize(), unit_rx * c + unit_ry * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rx + unit_rz).normalize(), unit_rx * c + unit_rz * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);

    assert_relative_eq!((unit_ry + unit_rs).normalize(), unit_ry * c + unit_rs * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_ry + unit_rx).normalize(), unit_ry * c + unit_rx * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_ry + unit_ry).normalize(), unit_ry,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_ry + unit_rz).normalize(), unit_ry * c + unit_rz * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);

    assert_relative_eq!((unit_rz + unit_rs).normalize(), unit_rz * c + unit_rs * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rz + unit_rx).normalize(), unit_rz * c + unit_rx * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rz + unit_ry).normalize(), unit_rz * c + unit_ry * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!((unit_rz + unit_rz).normalize(), unit_rz,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
}

#[test]
fn test_dual_quaternion_normalize3() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_rs + unit_ds).normalize(), unit_rs + unit_ds);
    assert_eq!((unit_rs + unit_dx).normalize(), unit_rs + unit_dx);
    assert_eq!((unit_rs + unit_dy).normalize(), unit_rs + unit_dy);
    assert_eq!((unit_rs + unit_dz).normalize(), unit_rs + unit_dz);

    assert_eq!((unit_rx + unit_ds).normalize(), unit_rx + unit_ds);
    assert_eq!((unit_rx + unit_dx).normalize(), unit_rx + unit_dx);
    assert_eq!((unit_rx + unit_dy).normalize(), unit_rx + unit_dy);
    assert_eq!((unit_rx + unit_dz).normalize(), unit_rx + unit_dz);

    assert_eq!((unit_ry + unit_ds).normalize(), unit_ry + unit_ds);
    assert_eq!((unit_ry + unit_dx).normalize(), unit_ry + unit_dx);
    assert_eq!((unit_ry + unit_dy).normalize(), unit_ry + unit_dy);
    assert_eq!((unit_ry + unit_dz).normalize(), unit_ry + unit_dz);

    assert_eq!((unit_rz + unit_ds).normalize(), unit_rz + unit_ds);
    assert_eq!((unit_rz + unit_dx).normalize(), unit_rz + unit_dx);
    assert_eq!((unit_rz + unit_dy).normalize(), unit_rz + unit_dy);
    assert_eq!((unit_rz + unit_dz).normalize(), unit_rz + unit_dz);

    assert_eq!((unit_ds + unit_rs).normalize(), unit_ds + unit_rs);
    assert_eq!((unit_ds + unit_rx).normalize(), unit_ds + unit_rx);
    assert_eq!((unit_ds + unit_ry).normalize(), unit_ds + unit_ry);
    assert_eq!((unit_ds + unit_rz).normalize(), unit_ds + unit_rz);

    assert_eq!((unit_dx + unit_rs).normalize(), unit_dx + unit_rs);
    assert_eq!((unit_dx + unit_rx).normalize(), unit_dx + unit_rx);
    assert_eq!((unit_dx + unit_ry).normalize(), unit_dx + unit_ry);
    assert_eq!((unit_dx + unit_rz).normalize(), unit_dx + unit_rz);

    assert_eq!((unit_dy + unit_rs).normalize(), unit_dy + unit_rs);
    assert_eq!((unit_dy + unit_rx).normalize(), unit_dy + unit_rx);
    assert_eq!((unit_dy + unit_ry).normalize(), unit_dy + unit_ry);
    assert_eq!((unit_dy + unit_rz).normalize(), unit_dy + unit_rz);

    assert_eq!((unit_dz + unit_rs).normalize(), unit_dz + unit_rs);
    assert_eq!((unit_dz + unit_rx).normalize(), unit_dz + unit_rx);
    assert_eq!((unit_dz + unit_ry).normalize(), unit_dz + unit_ry);
    assert_eq!((unit_dz + unit_rz).normalize(), unit_dz + unit_rz);
}

#[test]
fn test_dual_quaternion_try_normalize1() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_eq!(unit_rs.try_normalize(<f64>::EPSILON), Some(unit_rs));
    assert_eq!(unit_rx.try_normalize(<f64>::EPSILON), Some(unit_rx));
    assert_eq!(unit_ry.try_normalize(<f64>::EPSILON), Some(unit_ry));
    assert_eq!(unit_rz.try_normalize(<f64>::EPSILON), Some(unit_rz));
}

#[test]
fn test_dual_quaternion_try_normalize2() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!(unit_ds.try_normalize(<f64>::EPSILON), None);
    assert_eq!(unit_dx.try_normalize(<f64>::EPSILON), None);
    assert_eq!(unit_dy.try_normalize(<f64>::EPSILON), None);
    assert_eq!(unit_dz.try_normalize(<f64>::EPSILON), None);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_try_normalize3() {
    #[track_caller]
    fn check_apply(lhs: DualQuaternion<f64>, rhs: DualQuaternion<f64>) {
        assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }

    let c = f64::sqrt(1_f64 / 2_f64);
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    check_apply((unit_rs + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_rs);
    check_apply((unit_rs + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_rs * c + unit_rx * c);
    check_apply((unit_rs + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_rs * c + unit_ry * c);
    check_apply((unit_rs + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_rs * c + unit_rz * c);

    check_apply((unit_rx + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_rx * c + unit_rs * c);
    check_apply((unit_rx + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_rx);
    check_apply((unit_rx + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_rx * c + unit_ry * c);
    check_apply((unit_rx + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_rx * c + unit_rz * c);

    check_apply((unit_ry + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_ry * c + unit_rs * c);
    check_apply((unit_ry + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_ry * c + unit_rx * c);
    check_apply((unit_ry + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_ry);
    check_apply((unit_ry + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_ry * c + unit_rz * c);

    check_apply((unit_rz + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_rz * c + unit_rs * c);
    check_apply((unit_rz + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_rz * c + unit_rx * c);
    check_apply((unit_rz + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_rz * c + unit_ry * c);
    check_apply((unit_rz + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_rz);
}

#[test]
fn test_dual_quaternion_try_normalize4() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_rs + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_ds);
    assert_eq!((unit_rs + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_dx);
    assert_eq!((unit_rs + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_dy);
    assert_eq!((unit_rs + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_dz);

    assert_eq!((unit_rx + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_ds);
    assert_eq!((unit_rx + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_dx);
    assert_eq!((unit_rx + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_dy);
    assert_eq!((unit_rx + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_dz);

    assert_eq!((unit_ry + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_ds);
    assert_eq!((unit_ry + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_dx);
    assert_eq!((unit_ry + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_dy);
    assert_eq!((unit_ry + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_dz);

    assert_eq!((unit_rz + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_ds);
    assert_eq!((unit_rz + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_dx);
    assert_eq!((unit_rz + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_dy);
    assert_eq!((unit_rz + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_dz);

    assert_eq!((unit_ds + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_rs);
    assert_eq!((unit_ds + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_rx);
    assert_eq!((unit_ds + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_ry);
    assert_eq!((unit_ds + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_rz);

    assert_eq!((unit_dx + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_rs);
    assert_eq!((unit_dx + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_rx);
    assert_eq!((unit_dx + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_ry);
    assert_eq!((unit_dx + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_rz);

    assert_eq!((unit_dy + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_rs);
    assert_eq!((unit_dy + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_rx);
    assert_eq!((unit_dy + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_ry);
    assert_eq!((unit_dy + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_rz);

    assert_eq!((unit_dz + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_rs);
    assert_eq!((unit_dz + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_rx);
    assert_eq!((unit_dz + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_ry);
    assert_eq!((unit_dz + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_rz);
}

#[test]
fn test_dual_quaternion_try_normalize5() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_ds + unit_ds).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_ds + unit_dx).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_ds + unit_dy).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_ds + unit_dz).try_normalize(<f64>::EPSILON), None);

    assert_eq!((unit_dx + unit_ds).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dx + unit_dx).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dx + unit_dy).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dx + unit_dz).try_normalize(<f64>::EPSILON), None);

    assert_eq!((unit_dy + unit_ds).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dy + unit_dx).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dy + unit_dy).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dy + unit_dz).try_normalize(<f64>::EPSILON), None);

    assert_eq!((unit_dz + unit_ds).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dz + unit_dx).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dz + unit_dy).try_normalize(<f64>::EPSILON), None);
    assert_eq!((unit_dz + unit_dz).try_normalize(<f64>::EPSILON), None);
}
