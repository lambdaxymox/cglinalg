use approx_cmp::{
    assert_abs_diff_eq,
    assert_relative_eq,
};
use cglinalg_core::{
    Normed,
    Quaternion,
    Vector3,
};

use core::f64;

#[track_caller]
fn assert_combined_eq<S>(result: Quaternion<S>, expected: Quaternion<S>, a_tol: S, r_tol: S)
where
    S: cglinalg_numeric::SimdScalarFloat,
{
    let tolerance = a_tol + r_tol * expected.magnitude();
    assert_abs_diff_eq!(result, expected, abs_diff_all <= tolerance);
}

#[test]
fn test_quaternion_exp_zero() {
    let zero: Quaternion<f64> = Quaternion::zero();
    let unit_s: Quaternion<f64> = Quaternion::identity();

    assert_eq!(zero.exp(), unit_s);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_1() {
    let pi = f64::consts::PI;

    let unit_s = Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64);
    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    assert_relative_eq!(( unit_x * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_x * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_y * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_y * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_z * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_z * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_2() {
    let pi = f64::consts::PI;

    let unit_s = Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64);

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

    assert_relative_eq!((unit_px_py * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_px_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_py_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_py_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_3() {
    let pi = f64::consts::PI;

    let unit_s = Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64);

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    assert_relative_eq!((unit_px_py_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_py_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_pz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_nz * pi).exp(), -unit_s, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_over_two_1() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    assert_relative_eq!(( unit_x * pi_over_two).exp(),  unit_x, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_x * pi_over_two).exp(), -unit_x, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_y * pi_over_two).exp(),  unit_y, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_y * pi_over_two).exp(), -unit_y, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_z * pi_over_two).exp(),  unit_z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_z * pi_over_two).exp(), -unit_z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_over_two_2() {
    let pi_over_two = f64::consts::FRAC_PI_2;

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

    assert_relative_eq!((unit_px_py * pi_over_two).exp(), unit_px_py, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny * pi_over_two).exp(), unit_px_ny, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py * pi_over_two).exp(), unit_nx_py, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny * pi_over_two).exp(), unit_nx_ny, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_px_pz * pi_over_two).exp(), unit_px_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_nz * pi_over_two).exp(), unit_px_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_pz * pi_over_two).exp(), unit_nx_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_nz * pi_over_two).exp(), unit_nx_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_py_pz * pi_over_two).exp(), unit_py_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_py_nz * pi_over_two).exp(), unit_py_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_pz * pi_over_two).exp(), unit_ny_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_nz * pi_over_two).exp(), unit_ny_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_over_two_3() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    assert_relative_eq!((unit_px_py_pz * pi_over_two).exp(), unit_px_py_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_py_nz * pi_over_two).exp(), unit_px_py_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_pz * pi_over_two).exp(), unit_px_ny_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_nz * pi_over_two).exp(), unit_px_ny_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_pz * pi_over_two).exp(), unit_nx_py_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_nz * pi_over_two).exp(), unit_nx_py_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_pz * pi_over_two).exp(), unit_nx_ny_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_nz * pi_over_two).exp(), unit_nx_ny_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_over_four_1() {
    let pi_over_four = f64::consts::FRAC_PI_4;

    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    let expected_px = Quaternion::new(1_f64,  1_f64,  0_f64,  0_f64).normalize();
    let expected_nx = Quaternion::new(1_f64, -1_f64,  0_f64,  0_f64).normalize();
    let expected_py = Quaternion::new(1_f64,  0_f64,  1_f64,  0_f64).normalize();
    let expected_ny = Quaternion::new(1_f64,  0_f64, -1_f64,  0_f64).normalize();
    let expected_pz = Quaternion::new(1_f64,  0_f64,  0_f64,  1_f64).normalize();
    let expected_nz = Quaternion::new(1_f64,  0_f64,  0_f64, -1_f64).normalize();

    assert_relative_eq!(( unit_x * pi_over_four).exp(), expected_px, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_y * pi_over_four).exp(), expected_py, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(( unit_z * pi_over_four).exp(), expected_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_x * pi_over_four).exp(), expected_nx, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_y * pi_over_four).exp(), expected_ny, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_z * pi_over_four).exp(), expected_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_over_four_2() {
    let pi_over_four = f64::consts::FRAC_PI_4;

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

    let expected_px_py = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64,  1_f64 / 2_f64, 0_f64);
    let expected_px_ny = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64, -1_f64 / 2_f64, 0_f64);
    let expected_nx_py = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64,  1_f64 / 2_f64, 0_f64);
    let expected_nx_ny = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64, -1_f64 / 2_f64, 0_f64);

    let expected_px_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64, 0_f64,  1_f64 / 2_f64);
    let expected_px_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64, 0_f64, -1_f64 / 2_f64);
    let expected_nx_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64, 0_f64,  1_f64 / 2_f64);
    let expected_nx_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64, 0_f64, -1_f64 / 2_f64);

    let expected_py_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / 2_f64,  1_f64 / 2_f64);
    let expected_py_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / 2_f64, -1_f64 / 2_f64);
    let expected_ny_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / 2_f64,  1_f64 / 2_f64);
    let expected_ny_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / 2_f64, -1_f64 / 2_f64);

    assert_relative_eq!((unit_px_py * pi_over_four).exp(), expected_px_py, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny * pi_over_four).exp(), expected_px_ny, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py * pi_over_four).exp(), expected_nx_py, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny * pi_over_four).exp(), expected_nx_ny, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_px_pz * pi_over_four).exp(), expected_px_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_nz * pi_over_four).exp(), expected_px_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_pz * pi_over_four).exp(), expected_nx_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_nz * pi_over_four).exp(), expected_nx_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!((unit_py_pz * pi_over_four).exp(), expected_py_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_py_nz * pi_over_four).exp(), expected_py_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_pz * pi_over_four).exp(), expected_ny_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_ny_nz * pi_over_four).exp(), expected_ny_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_unit_vectors_times_pi_over_four_3() {
    let pi_over_four = f64::consts::FRAC_PI_4;
    let sqrt_2_inv = 1_f64 / f64::sqrt(2_f64);
    let sqrt_6_inv = 1_f64 / f64::sqrt(6_f64);

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    let expected_px_py_pz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv,  sqrt_6_inv,  sqrt_6_inv);
    let expected_px_py_nz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv,  sqrt_6_inv, -sqrt_6_inv);
    let expected_px_ny_pz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv, -sqrt_6_inv,  sqrt_6_inv);
    let expected_px_ny_nz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv, -sqrt_6_inv, -sqrt_6_inv);
    let expected_nx_py_pz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv,  sqrt_6_inv,  sqrt_6_inv);
    let expected_nx_py_nz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv,  sqrt_6_inv, -sqrt_6_inv);
    let expected_nx_ny_pz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv, -sqrt_6_inv,  sqrt_6_inv);
    let expected_nx_ny_nz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv, -sqrt_6_inv, -sqrt_6_inv);

    assert_relative_eq!((unit_px_py_pz * pi_over_four).exp(), expected_px_py_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_py_nz * pi_over_four).exp(), expected_px_py_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_pz * pi_over_four).exp(), expected_px_ny_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_nz * pi_over_four).exp(), expected_px_ny_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_pz * pi_over_four).exp(), expected_nx_py_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_nz * pi_over_four).exp(), expected_nx_py_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_pz * pi_over_four).exp(), expected_nx_ny_pz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_nz * pi_over_four).exp(), expected_nx_ny_nz, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_1() {
    let pi = f64::consts::PI;
    let unit_s = Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64);
    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s + -unit_x * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s +  unit_x * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_x * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s +  unit_y * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_y * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s +  unit_z * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_z * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_2() {
    let pi = f64::consts::PI;

    let unit_s = Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64);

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

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s + unit_px_py * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);

        assert_combined_eq((s + unit_px_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);

        assert_combined_eq((s + unit_py_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_py_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_ny_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_ny_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_3() {
    let pi = f64::consts::PI;

    let unit_s = Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64);

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s + unit_px_py_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_py_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny_pz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny_nz * pi).exp(), -exp_s * unit_s, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_over_two_1() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s +  unit_x * pi_over_two).exp(), exp_s *  unit_x, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_x * pi_over_two).exp(), exp_s * -unit_x, 1e-8, 1e-8);
        assert_combined_eq((s +  unit_y * pi_over_two).exp(), exp_s *  unit_y, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_y * pi_over_two).exp(), exp_s * -unit_y, 1e-8, 1e-8);
        assert_combined_eq((s +  unit_z * pi_over_two).exp(), exp_s *  unit_z, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_z * pi_over_two).exp(), exp_s * -unit_z, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_over_two_2() {
    let pi_over_two = f64::consts::FRAC_PI_2;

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

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s + unit_px_py * pi_over_two).exp(), exp_s * unit_px_py, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny * pi_over_two).exp(), exp_s * unit_px_ny, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py * pi_over_two).exp(), exp_s * unit_nx_py, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny * pi_over_two).exp(), exp_s * unit_nx_ny, 1e-8, 1e-8);

        assert_combined_eq((s + unit_px_pz * pi_over_two).exp(), exp_s * unit_px_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_nz * pi_over_two).exp(), exp_s * unit_px_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_pz * pi_over_two).exp(), exp_s * unit_nx_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_nz * pi_over_two).exp(), exp_s * unit_nx_nz, 1e-8, 1e-8);

        assert_combined_eq((s + unit_py_pz * pi_over_two).exp(), exp_s * unit_py_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_py_nz * pi_over_two).exp(), exp_s * unit_py_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_ny_pz * pi_over_two).exp(), exp_s * unit_ny_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_ny_nz * pi_over_two).exp(), exp_s * unit_ny_nz, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_over_two_3() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s + unit_px_py_pz * pi_over_two).exp(), exp_s * unit_px_py_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_py_nz * pi_over_two).exp(), exp_s * unit_px_py_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny_pz * pi_over_two).exp(), exp_s * unit_px_ny_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny_nz * pi_over_two).exp(), exp_s * unit_px_ny_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py_pz * pi_over_two).exp(), exp_s * unit_nx_py_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py_nz * pi_over_two).exp(), exp_s * unit_nx_py_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny_pz * pi_over_two).exp(), exp_s * unit_nx_ny_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny_nz * pi_over_two).exp(), exp_s * unit_nx_ny_nz, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_over_four_1() {
    let pi_over_four = f64::consts::FRAC_PI_4;

    let unit_x = Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64);
    let unit_y = Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64);
    let unit_z = Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64);

    let expected_px = Quaternion::new(1_f64,  1_f64,  0_f64,  0_f64).normalize();
    let expected_nx = Quaternion::new(1_f64, -1_f64,  0_f64,  0_f64).normalize();
    let expected_py = Quaternion::new(1_f64,  0_f64,  1_f64,  0_f64).normalize();
    let expected_ny = Quaternion::new(1_f64,  0_f64, -1_f64,  0_f64).normalize();
    let expected_pz = Quaternion::new(1_f64,  0_f64,  0_f64,  1_f64).normalize();
    let expected_nz = Quaternion::new(1_f64,  0_f64,  0_f64, -1_f64).normalize();

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s +  unit_x * pi_over_four).exp(), exp_s * expected_px, 1e-8, 1e-8);
        assert_combined_eq((s +  unit_y * pi_over_four).exp(), exp_s * expected_py, 1e-8, 1e-8);
        assert_combined_eq((s +  unit_z * pi_over_four).exp(), exp_s * expected_pz, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_x * pi_over_four).exp(), exp_s * expected_nx, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_y * pi_over_four).exp(), exp_s * expected_ny, 1e-8, 1e-8);
        assert_combined_eq((s + -unit_z * pi_over_four).exp(), exp_s * expected_nz, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_over_four_2() {
    let pi_over_four = f64::consts::FRAC_PI_4;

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

    let expected_px_py = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64,  1_f64 / 2_f64, 0_f64);
    let expected_px_ny = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64, -1_f64 / 2_f64, 0_f64);
    let expected_nx_py = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64,  1_f64 / 2_f64, 0_f64);
    let expected_nx_ny = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64, -1_f64 / 2_f64, 0_f64);

    let expected_px_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64, 0_f64,  1_f64 / 2_f64);
    let expected_px_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64),  1_f64 / 2_f64, 0_f64, -1_f64 / 2_f64);
    let expected_nx_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64, 0_f64,  1_f64 / 2_f64);
    let expected_nx_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64), -1_f64 / 2_f64, 0_f64, -1_f64 / 2_f64);

    let expected_py_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / 2_f64,  1_f64 / 2_f64);
    let expected_py_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / 2_f64, -1_f64 / 2_f64);
    let expected_ny_pz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / 2_f64,  1_f64 / 2_f64);
    let expected_ny_nz = Quaternion::new(1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / 2_f64, -1_f64 / 2_f64);

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s + unit_px_py * pi_over_four).exp(), exp_s * expected_px_py, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny * pi_over_four).exp(), exp_s * expected_px_ny, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py * pi_over_four).exp(), exp_s * expected_nx_py, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny * pi_over_four).exp(), exp_s * expected_nx_ny, 1e-8, 1e-8);

        assert_combined_eq((s + unit_px_pz * pi_over_four).exp(), exp_s * expected_px_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_nz * pi_over_four).exp(), exp_s * expected_px_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_pz * pi_over_four).exp(), exp_s * expected_nx_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_nz * pi_over_four).exp(), exp_s * expected_nx_nz, 1e-8, 1e-8);

        assert_combined_eq((s + unit_py_pz * pi_over_four).exp(), exp_s * expected_py_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_py_nz * pi_over_four).exp(), exp_s * expected_py_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_ny_pz * pi_over_four).exp(), exp_s * expected_ny_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_ny_nz * pi_over_four).exp(), exp_s * expected_ny_nz, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_scaled_vectors_times_pi_over_four_3() {
    let pi_over_four = f64::consts::FRAC_PI_4;
    let sqrt_2_inv = 1_f64 / f64::sqrt(2_f64);
    let sqrt_6_inv = 1_f64 / f64::sqrt(6_f64);

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    let expected_px_py_pz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv,  sqrt_6_inv,  sqrt_6_inv);
    let expected_px_py_nz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv,  sqrt_6_inv, -sqrt_6_inv);
    let expected_px_ny_pz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv, -sqrt_6_inv,  sqrt_6_inv);
    let expected_px_ny_nz = Quaternion::new(sqrt_2_inv,  sqrt_6_inv, -sqrt_6_inv, -sqrt_6_inv);
    let expected_nx_py_pz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv,  sqrt_6_inv,  sqrt_6_inv);
    let expected_nx_py_nz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv,  sqrt_6_inv, -sqrt_6_inv);
    let expected_nx_ny_pz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv, -sqrt_6_inv,  sqrt_6_inv);
    let expected_nx_ny_nz = Quaternion::new(sqrt_2_inv, -sqrt_6_inv, -sqrt_6_inv, -sqrt_6_inv);

    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let s = Quaternion::new(scale, 0_f64, 0_f64, 0_f64);
        let exp_s = scale.exp();

        assert_combined_eq((s + unit_px_py_pz * pi_over_four).exp(), exp_s * expected_px_py_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_py_nz * pi_over_four).exp(), exp_s * expected_px_py_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny_pz * pi_over_four).exp(), exp_s * expected_px_ny_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_px_ny_nz * pi_over_four).exp(), exp_s * expected_px_ny_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py_pz * pi_over_four).exp(), exp_s * expected_nx_py_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_py_nz * pi_over_four).exp(), exp_s * expected_nx_py_nz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny_pz * pi_over_four).exp(), exp_s * expected_nx_ny_pz, 1e-8, 1e-8);
        assert_combined_eq((s + unit_nx_ny_nz * pi_over_four).exp(), exp_s * expected_nx_ny_nz, 1e-8, 1e-8);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_positive_scalars() {
    let scalars = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scalar in scalars.iter().copied() {
        let q = Quaternion::new(scalar, 0_f64, 0_f64, 0_f64);
        let expected = Quaternion::from_parts(scalar.exp(), Vector3::zero());
        let result = q.exp();

        assert_eq!(result, expected);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_negative_scalars() {
    let scalars = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];

    for scalar in scalars.iter().copied() {
        let q = Quaternion::new(scalar, 0_f64, 0_f64, 0_f64);
        let expected = Quaternion::from_parts(scalar.exp(), Vector3::zero());
        let result = q.exp();

        assert_eq!(result, expected);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_positive_scalars_unit_vectors_times_pi() {
    let pi = f64::consts::PI;
    let unit_s = Quaternion::unit_s();
    let scalars = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    let vectors = [
        Vector3::new( 2_f64,  3_f64,   4_f64).normalize(),
        Vector3::new(-5_f64,  6_f64,  -6_f64).normalize(),
        Vector3::new( 6_f64,  1_f64,  -9_f64).normalize(),
        Vector3::new( 16_f64, 2_f64,   5_f64).normalize(),
        Vector3::new( 1_f64,  19_f64, -10_f64).normalize(),
        Vector3::new( 3_f64,  14_f64, -8_f64).normalize(),
        Vector3::new( 4_f64,  17_f64,  6_f64).normalize(),
        Vector3::new( 18_f64, 14_f64, -5_f64).normalize(),
        Vector3::new(-18_f64, 3_f64,  -3_f64).normalize(),
    ];

    for scalar in scalars.iter().copied() {
        for vector in vectors.iter().copied() {
            let s = Quaternion::from_real(scalar);
            let v = Quaternion::from_pure(pi * vector);
            let exp_s = scalar.exp();

            let expected = -exp_s * unit_s;
            let result = (s + v).exp();

            assert_combined_eq(result, expected, 1e-8, 1e-8);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_negative_scalars_unit_vectors_times_pi() {
    let pi = f64::consts::PI;
    let unit_s = Quaternion::unit_s();
    let scalars = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];
    let vectors = [
        Vector3::new( 2_f64,  3_f64,   4_f64).normalize(),
        Vector3::new(-5_f64,  6_f64,  -6_f64).normalize(),
        Vector3::new( 6_f64,  1_f64,  -9_f64).normalize(),
        Vector3::new( 16_f64, 2_f64,   5_f64).normalize(),
        Vector3::new( 1_f64,  19_f64, -10_f64).normalize(),
        Vector3::new( 3_f64,  14_f64, -8_f64).normalize(),
        Vector3::new( 4_f64,  17_f64,  6_f64).normalize(),
        Vector3::new( 18_f64, 14_f64, -5_f64).normalize(),
        Vector3::new(-18_f64, 3_f64,  -3_f64).normalize(),
    ];

    for scalar in scalars.iter().copied() {
        for vector in vectors.iter().copied() {
            let s = Quaternion::from_real(scalar);
            let v = Quaternion::from_pure(pi * vector);
            let exp_s = scalar.exp();

            let expected = -exp_s * unit_s;
            let result = (s + v).exp();

            assert_combined_eq(result, expected, 1e-8, 1e-8);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_positive_scalars_unit_vectors_times_pi_over_two() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let scalars = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    let vectors = [
        Vector3::new( 2_f64,  3_f64,   4_f64).normalize(),
        Vector3::new(-5_f64,  6_f64,  -6_f64).normalize(),
        Vector3::new( 6_f64,  1_f64,  -9_f64).normalize(),
        Vector3::new( 16_f64, 2_f64,   5_f64).normalize(),
        Vector3::new( 1_f64,  19_f64, -10_f64).normalize(),
        Vector3::new( 3_f64,  14_f64, -8_f64).normalize(),
        Vector3::new( 4_f64,  17_f64,  6_f64).normalize(),
        Vector3::new( 18_f64, 14_f64, -5_f64).normalize(),
        Vector3::new(-18_f64, 3_f64,  -3_f64).normalize(),
    ];

    for scalar in scalars.iter().copied() {
        for vector in vectors.iter().copied() {
            let s = Quaternion::from_real(scalar);
            let v = Quaternion::from_pure(vector);
            let exp_s = scalar.exp();

            let expected = exp_s * v;
            let result = (s + pi_over_two * v).exp();

            assert_combined_eq(result, expected, 1e-8, 1e-8);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_negative_scalars_unit_vectors_times_pi_over_two() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let scalars = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];
    let vectors = [
        Vector3::new( 2_f64,  3_f64,   4_f64).normalize(),
        Vector3::new(-5_f64,  6_f64,  -6_f64).normalize(),
        Vector3::new( 6_f64,  1_f64,  -9_f64).normalize(),
        Vector3::new( 16_f64, 2_f64,   5_f64).normalize(),
        Vector3::new( 1_f64,  19_f64, -10_f64).normalize(),
        Vector3::new( 3_f64,  14_f64, -8_f64).normalize(),
        Vector3::new( 4_f64,  17_f64,  6_f64).normalize(),
        Vector3::new( 18_f64, 14_f64, -5_f64).normalize(),
        Vector3::new(-18_f64, 3_f64,  -3_f64).normalize(),
    ];

    for scalar in scalars.iter().copied() {
        for vector in vectors.iter().copied() {
            let s = Quaternion::from_real(scalar);
            let v = Quaternion::from_pure(vector);
            let exp_s = scalar.exp();

            let expected = exp_s * v;
            let result = (s + pi_over_two * v).exp();

            assert_combined_eq(result, expected, 1e-8, 1e-8);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp() {
    let quaternions = [
        Quaternion::new( 1_f64,   2_f64,  3_f64,   4_f64),
        Quaternion::new( 2_f64,  -5_f64,  6_f64,  -6_f64),
        Quaternion::new( 13_f64,  6_f64,  1_f64,  -9_f64),
        Quaternion::new(-4_f64,   16_f64, 2_f64,   5_f64),
        Quaternion::new( 2_f64,   1_f64,  19_f64, -10_f64),
        Quaternion::new(-8_f64,   3_f64,  14_f64, -8_f64),
        Quaternion::new( 3_f64,   4_f64,  17_f64,  6_f64),
        Quaternion::new( 16_f64,  18_f64, 14_f64, -5_f64),
        Quaternion::new( 10_f64, -18_f64, 3_f64,  -3_f64),
    ];
    let expected_quaternions = [
        Quaternion::new( 1.693922723683300_f64,     -0.7895596245415585_f64,     -1.184339436812338_f64,     -1.579119249083117_f64),
        Quaternion::new(-6.734516868667506_f64,      1.543562669987731_f64,      -1.852275203985277_f64,      1.852275203985277_f64),
        Quaternion::new(-58577.23865565612_f64,     -242213.3006510999_f64,      -40368.88344184999_f64,      363319.9509766499_f64),
        Quaternion::new(-0.007078705936774536_f64,  -0.01600994919195674_f64,    -0.002001243648994592_f64,  -0.005003109122486480_f64),
        Quaternion::new(-6.495234330006079_f64,      0.1638952325549190_f64,      3.114009418543462_f64,     -1.638952325549190_f64),
        Quaternion::new(-0.0002580275339786197_f64, -0.00003921216230097496_f64, -0.0001829900907378831_f64,  0.0001045657661359332_f64),
        Quaternion::new( 18.62751042042272_f64,     -1.627399545283701_f64,      -6.916448067455730_f64,     -2.441099317925552_f64),
        Quaternion::new(-1910670.077089800,         -6691249.278276427_f64,      -5204304.994214999_f64,      1858680.355076785_f64),
        Quaternion::new( 20642.96092794864_f64,      7478.391579342256_f64,      -1246.398596557043_f64,      1246.398596557043_f64),
    ];

    for i in 0..quaternions.len() {
        let expected = expected_quaternions[i];
        let result = quaternions[i].exp();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_exp_inverse() {
    let quaternions = [
        Quaternion::new( 1_f64,   2_f64,  3_f64,   4_f64),
        Quaternion::new( 2_6f64, -5_f64,  6_f64,  -6_f64),
        Quaternion::new( 13_f64,  6_f64,  1_f64,  -9_f64),
        Quaternion::new(-4_f64,   16_f64, 2_f64,   5_f64),
        Quaternion::new( 2_f64,   1_f64,  19_f64, -10_f64),
        Quaternion::new(-8_f64,   3_f64,  14_f64, -8_f64),
        Quaternion::new( 3_f64,   4_f64,  17_f64,  6_f64),
        Quaternion::new( 16_f64,  18_f64, 14_f64, -5_f64),
        Quaternion::new( 10_f64, -18_f64, 3_f64,  -3_f64),
    ];

    for q in quaternions.iter().copied() {
        let expected = Quaternion::identity();
        let result = (-q).exp() * q.exp();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_conjugate_commutes_with_exp() {
    let quaternions = [
        Quaternion::new( 1_f64,   2_f64,  3_f64,   4_f64),
        Quaternion::new( 2_f64,  -5_f64,  6_f64,  -6_f64),
        Quaternion::new( 13_f64,  6_f64,  1_f64,  -9_f64),
        Quaternion::new(-4_f64,   16_f64, 2_f64,   5_f64),
        Quaternion::new( 2_f64,   1_f64,  19_f64, -10_f64),
        Quaternion::new(-8_f64,   3_f64,  14_f64, -8_f64),
        Quaternion::new( 3_f64,   4_f64,  17_f64,  6_f64),
        Quaternion::new( 16_f64,  18_f64, 14_f64, -5_f64),
        Quaternion::new( 10_f64, -18_f64, 3_f64,  -3_f64),
    ];

    for q in quaternions.iter().copied() {
        let result = q.exp().conjugate();
        let expected = q.conjugate().exp();

        assert_eq!(result, expected);
    }
}
