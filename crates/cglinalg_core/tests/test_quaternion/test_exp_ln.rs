use approx_cmp::assert_relative_eq;
use cglinalg_core::{Normed, Quaternion, Unit, Vector3};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
#[test]
fn test_quaternion_ln_exp_pi_unit_pure_quaternions1() {
    let pi = f64::consts::PI;

    let unit_x = Quaternion::unit_x();
    let unit_y = Quaternion::unit_y();
    let unit_z = Quaternion::unit_z();
    let zero = Quaternion::zero();

    assert_relative_eq!(( unit_x * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_x * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_y * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_y * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_z * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_z * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_ln_exp_pi_unit_pure_quaternions2() {
    let pi = f64::consts::PI;

    let unit_px_py = Quaternion::new(0_f64,  1_f64,  1_f64, 0_f64).normalize();
    let unit_px_ny = Quaternion::new(0_f64,  1_f64, -1_f64, 0_f64).normalize();
    let unit_nx_py = Quaternion::new(0_f64, -1_f64,  1_f64, 0_f64).normalize();
    let unit_nx_ny = Quaternion::new(0_f64, -1_f64, -1_f64, 0_f64).normalize();

    let unit_px_pz = Quaternion::new(0_f64,  1_f64, 0_f64,  1_f64).normalize();
    let unit_px_nz = Quaternion::new(0_f64,  1_f64, 0_f64, -1_f64).normalize();
    let unit_nx_pz = Quaternion::new(0_f64, -1_f64, 0_f64,  1_f64).normalize();
    let unit_nx_nz = Quaternion::new(0_f64, -1_f64, 0_f64, -1_f64).normalize();

    let unit_py_pz = Quaternion::new(0_f64, 0_f64,  1_f64,  1_f64).normalize();
    let unit_py_nz = Quaternion::new(0_f64, 0_f64,  1_f64, -1_f64).normalize();
    let unit_ny_pz = Quaternion::new(0_f64, 0_f64, -1_f64,  1_f64).normalize();
    let unit_ny_nz = Quaternion::new(0_f64, 0_f64, -1_f64, -1_f64).normalize();

    let zero = Quaternion::zero();

    assert_relative_eq!((unit_px_py * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_px_pz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_nz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_pz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_nz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_py_pz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_py_nz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_pz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_nz * pi).exp().ln(), zero, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_ln_exp_inside_principal_branch_xy() {
    let scalar = 100_f64;
    let norm_vector = f64::consts::PI - 2_f64 * <f64>::EPSILON;
    let axis = Unit::from_value(Vector3::unit_z());
    for i in 0..400 {
        let angle = Radians(f64::consts::FRAC_PI_8 * (i as f64));
        let vector = (Quaternion::from_axis_angle(&axis, angle) * norm_vector).vector();
        let quaternion = Quaternion::from_parts(scalar, vector);
        let expected = quaternion;
        let result = quaternion.exp().ln();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_ln_exp_inside_principal_branch_yz() {
    let scalar = 100_f64;
    let norm_vector = f64::consts::PI - 2_f64 * <f64>::EPSILON;
    let axis = Unit::from_value(Vector3::unit_x());
    for i in 0..400 {
        let angle = Radians(f64::consts::FRAC_PI_8 * (i as f64));
        let vector = (Quaternion::from_axis_angle(&axis, angle) * norm_vector).vector();
        let quaternion = Quaternion::from_parts(scalar, vector);
        let expected = quaternion;
        let result = quaternion.exp().ln();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_ln_exp_inside_principal_branch_zx() {
    let scalar = 100_f64;
    let norm_vector = f64::consts::PI - 2_f64 * <f64>::EPSILON;
    let axis = Unit::from_value(Vector3::unit_y());
    for i in 0..400 {
        let angle = Radians(f64::consts::FRAC_PI_8 * (i as f64));
        let vector = (Quaternion::from_axis_angle(&axis, angle) * norm_vector).vector();
        let quaternion = Quaternion::from_parts(scalar, vector);
        let expected = quaternion;
        let result = quaternion.exp().ln();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}
