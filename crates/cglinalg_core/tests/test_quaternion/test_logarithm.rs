use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Normed,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[test]
fn test_quaternion_logarithm_unit_s() {
    let unit_s = Quaternion::<f64>::identity();
    let zero = Quaternion::<f64>::zero();

    assert_eq!(unit_s.ln(), zero);
    assert_eq!((-unit_s).ln(), zero);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_1() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    assert_eq!(  unit_x.ln(),    unit_x  * pi_over_two);
    assert_eq!((-unit_x).ln(), (-unit_x) * pi_over_two);
    assert_eq!(  unit_y.ln(),    unit_y  * pi_over_two);
    assert_eq!((-unit_y).ln(), (-unit_y) * pi_over_two);
    assert_eq!(  unit_z.ln(),    unit_z  * pi_over_two);
    assert_eq!((-unit_z).ln(), (-unit_z) * pi_over_two);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_2() {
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

    assert_relative_eq!(unit_px_py.ln(), unit_px_py * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny.ln(), unit_px_ny * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py.ln(), unit_nx_py * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny.ln(), unit_nx_ny * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(unit_px_pz.ln(), unit_px_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_nz.ln(), unit_px_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_pz.ln(), unit_nx_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_nz.ln(), unit_nx_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(unit_py_pz.ln(), unit_py_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_py_nz.ln(), unit_py_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_ny_pz.ln(), unit_ny_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_ny_nz.ln(), unit_ny_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_3() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    assert_relative_eq!(unit_px_py_pz.ln(), unit_px_py_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_py_nz.ln(), unit_px_py_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny_pz.ln(), unit_px_ny_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny_nz.ln(), unit_px_ny_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py_pz.ln(), unit_nx_py_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py_nz.ln(), unit_nx_py_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny_pz.ln(), unit_nx_ny_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny_nz.ln(), unit_nx_ny_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_1() {
    let pi = f64::consts::PI;
    let pi_over_two = f64::consts::FRAC_PI_2;
    let log_pi = Quaternion::from_real(f64::ln(pi));

    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    assert_eq!((  unit_x  * pi).ln(), log_pi +   unit_x  * pi_over_two);
    assert_eq!(((-unit_x) * pi).ln(), log_pi + (-unit_x) * pi_over_two);
    assert_eq!((  unit_y  * pi).ln(), log_pi +   unit_y  * pi_over_two);
    assert_eq!(((-unit_y) * pi).ln(), log_pi + (-unit_y) * pi_over_two);
    assert_eq!((  unit_z  * pi).ln(), log_pi +   unit_z  * pi_over_two);
    assert_eq!(((-unit_z) * pi).ln(), log_pi + (-unit_z) * pi_over_two);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_2() {
    let pi = f64::consts::PI;
    let pi_over_two = f64::consts::FRAC_PI_2;
    let log_pi = Quaternion::from_real(f64::ln(pi));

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

    assert_eq!((unit_px_py * pi).ln(), log_pi + unit_px_py * pi_over_two);
    assert_eq!((unit_px_ny * pi).ln(), log_pi + unit_px_ny * pi_over_two);
    assert_eq!((unit_nx_py * pi).ln(), log_pi + unit_nx_py * pi_over_two);
    assert_eq!((unit_nx_ny * pi).ln(), log_pi + unit_nx_ny * pi_over_two);

    assert_eq!((unit_px_pz * pi).ln(), log_pi + unit_px_pz * pi_over_two);
    assert_eq!((unit_px_nz * pi).ln(), log_pi + unit_px_nz * pi_over_two);
    assert_eq!((unit_nx_pz * pi).ln(), log_pi + unit_nx_pz * pi_over_two);
    assert_eq!((unit_nx_nz * pi).ln(), log_pi + unit_nx_nz * pi_over_two);

    assert_eq!((unit_py_pz * pi).ln(), log_pi + unit_py_pz * pi_over_two);
    assert_eq!((unit_py_nz * pi).ln(), log_pi + unit_py_nz * pi_over_two);
    assert_eq!((unit_ny_pz * pi).ln(), log_pi + unit_ny_pz * pi_over_two);
    assert_eq!((unit_ny_nz * pi).ln(), log_pi + unit_ny_nz * pi_over_two);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_3() {
    let pi = f64::consts::PI;
    let pi_over_two = f64::consts::FRAC_PI_2;
    let log_pi = Quaternion::from_real(f64::ln(pi));

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    assert_relative_eq!((unit_px_py_pz * pi).ln(), log_pi + unit_px_py_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_py_nz * pi).ln(), log_pi + unit_px_py_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_pz * pi).ln(), log_pi + unit_px_ny_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_px_ny_nz * pi).ln(), log_pi + unit_px_ny_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_pz * pi).ln(), log_pi + unit_nx_py_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_py_nz * pi).ln(), log_pi + unit_nx_py_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_pz * pi).ln(), log_pi + unit_nx_ny_pz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((unit_nx_ny_nz * pi).ln(), log_pi + unit_nx_ny_nz * pi_over_two, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_over_two_1() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let log_pi_over_two = Quaternion::from_real(f64::ln(pi_over_two));

    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    assert_eq!((  unit_x  * pi_over_two).ln(), log_pi_over_two +   unit_x  * pi_over_two);
    assert_eq!(((-unit_x) * pi_over_two).ln(), log_pi_over_two + (-unit_x) * pi_over_two);
    assert_eq!((  unit_y  * pi_over_two).ln(), log_pi_over_two +   unit_y  * pi_over_two);
    assert_eq!(((-unit_y) * pi_over_two).ln(), log_pi_over_two + (-unit_y) * pi_over_two);
    assert_eq!((  unit_z  * pi_over_two).ln(), log_pi_over_two +   unit_z  * pi_over_two);
    assert_eq!(((-unit_z) * pi_over_two).ln(), log_pi_over_two + (-unit_z) * pi_over_two);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_over_two_2() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let log_pi_over_two = Quaternion::from_real(f64::ln(pi_over_two));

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

    assert_eq!((unit_px_py * pi_over_two).ln(), log_pi_over_two + unit_px_py * pi_over_two);
    assert_eq!((unit_px_ny * pi_over_two).ln(), log_pi_over_two + unit_px_ny * pi_over_two);
    assert_eq!((unit_nx_py * pi_over_two).ln(), log_pi_over_two + unit_nx_py * pi_over_two);
    assert_eq!((unit_nx_ny * pi_over_two).ln(), log_pi_over_two + unit_nx_ny * pi_over_two);

    assert_eq!((unit_px_pz * pi_over_two).ln(), log_pi_over_two + unit_px_pz * pi_over_two);
    assert_eq!((unit_px_nz * pi_over_two).ln(), log_pi_over_two + unit_px_nz * pi_over_two);
    assert_eq!((unit_nx_pz * pi_over_two).ln(), log_pi_over_two + unit_nx_pz * pi_over_two);
    assert_eq!((unit_nx_nz * pi_over_two).ln(), log_pi_over_two + unit_nx_nz * pi_over_two);

    assert_eq!((unit_py_pz * pi_over_two).ln(), log_pi_over_two + unit_py_pz * pi_over_two);
    assert_eq!((unit_py_nz * pi_over_two).ln(), log_pi_over_two + unit_py_nz * pi_over_two);
    assert_eq!((unit_ny_pz * pi_over_two).ln(), log_pi_over_two + unit_ny_pz * pi_over_two);
    assert_eq!((unit_ny_nz * pi_over_two).ln(), log_pi_over_two + unit_ny_nz * pi_over_two);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_over_two_3() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let log_pi_over_two = Quaternion::from_real(f64::ln(pi_over_two));

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    assert_relative_eq!(
        (unit_px_py_pz * pi_over_two).ln(),
        log_pi_over_two + unit_px_py_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_px_py_nz * pi_over_two).ln(),
        log_pi_over_two + unit_px_py_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_px_ny_pz * pi_over_two).ln(),
        log_pi_over_two + unit_px_ny_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_px_ny_nz * pi_over_two).ln(),
        log_pi_over_two + unit_px_ny_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_py_pz * pi_over_two).ln(),
        log_pi_over_two + unit_nx_py_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_py_nz * pi_over_two).ln(),
        log_pi_over_two + unit_nx_py_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_ny_pz * pi_over_two).ln(),
        log_pi_over_two + unit_nx_ny_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_ny_nz * pi_over_two).ln(),
        log_pi_over_two + unit_nx_ny_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_over_four_1() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let pi_over_four = f64::consts::FRAC_PI_4;
    let log_pi_over_four = Quaternion::from_real(f64::ln(pi_over_four));

    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    assert_eq!((  unit_x  * pi_over_four).ln(), log_pi_over_four +   unit_x  * pi_over_two);
    assert_eq!(((-unit_x) * pi_over_four).ln(), log_pi_over_four + (-unit_x) * pi_over_two);
    assert_eq!((  unit_y  * pi_over_four).ln(), log_pi_over_four +   unit_y  * pi_over_two);
    assert_eq!(((-unit_y) * pi_over_four).ln(), log_pi_over_four + (-unit_y) * pi_over_two);
    assert_eq!((  unit_z  * pi_over_four).ln(), log_pi_over_four +   unit_z  * pi_over_two);
    assert_eq!(((-unit_z) * pi_over_four).ln(), log_pi_over_four + (-unit_z) * pi_over_two);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_over_four_2() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let pi_over_four = f64::consts::FRAC_PI_4;
    let log_pi_over_four = Quaternion::from_real(f64::ln(pi_over_four));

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

    assert_eq!((unit_px_py * pi_over_four).ln(), log_pi_over_four + unit_px_py * pi_over_two);
    assert_eq!((unit_px_ny * pi_over_four).ln(), log_pi_over_four + unit_px_ny * pi_over_two);
    assert_eq!((unit_nx_py * pi_over_four).ln(), log_pi_over_four + unit_nx_py * pi_over_two);
    assert_eq!((unit_nx_ny * pi_over_four).ln(), log_pi_over_four + unit_nx_ny * pi_over_two);

    assert_eq!((unit_px_pz * pi_over_four).ln(), log_pi_over_four + unit_px_pz * pi_over_two);
    assert_eq!((unit_px_nz * pi_over_four).ln(), log_pi_over_four + unit_px_nz * pi_over_two);
    assert_eq!((unit_nx_pz * pi_over_four).ln(), log_pi_over_four + unit_nx_pz * pi_over_two);
    assert_eq!((unit_nx_nz * pi_over_four).ln(), log_pi_over_four + unit_nx_nz * pi_over_two);

    assert_eq!((unit_py_pz * pi_over_four).ln(), log_pi_over_four + unit_py_pz * pi_over_two);
    assert_eq!((unit_py_nz * pi_over_four).ln(), log_pi_over_four + unit_py_nz * pi_over_two);
    assert_eq!((unit_ny_pz * pi_over_four).ln(), log_pi_over_four + unit_ny_pz * pi_over_two);
    assert_eq!((unit_ny_nz * pi_over_four).ln(), log_pi_over_four + unit_ny_nz * pi_over_two);
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_pi_over_four_3() {
    let pi_over_two = f64::consts::FRAC_PI_2;
    let pi_over_four = f64::consts::FRAC_PI_4;
    let log_pi_over_four = Quaternion::from_real(f64::ln(pi_over_four));

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    assert_relative_eq!(
        (unit_px_py_pz * pi_over_four).ln(),
        log_pi_over_four + unit_px_py_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_px_py_nz * pi_over_four).ln(),
        log_pi_over_four + unit_px_py_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_px_ny_pz * pi_over_four).ln(),
        log_pi_over_four + unit_px_ny_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_px_ny_nz * pi_over_four).ln(),
        log_pi_over_four + unit_px_ny_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_py_pz * pi_over_four).ln(),
        log_pi_over_four + unit_nx_py_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_py_nz * pi_over_four).ln(),
        log_pi_over_four + unit_nx_py_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_ny_pz * pi_over_four).ln(),
        log_pi_over_four + unit_nx_ny_pz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        (unit_nx_ny_nz * pi_over_four).ln(),
        log_pi_over_four + unit_nx_ny_nz * pi_over_two,
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_positive_scalars() {
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        let log_scale = Quaternion::from_real(f64::ln(scale));
        let q_scale = Quaternion::from_real(scale);

        assert_relative_eq!(q_scale.ln(), log_scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_positive_scales_1() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    let unit_vectors = [unit_x, -unit_x, unit_y, -unit_y, unit_z, -unit_z];
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        for unit_vector in unit_vectors.iter().copied() {
            let log_scale = Quaternion::from_real(f64::ln(scale));
            let lhs = (unit_vector * scale).ln();
            let rhs = log_scale + unit_vector * pi_over_two;

            assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_positive_scales_2() {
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

    let unit_vectors = [
        unit_px_py, unit_px_ny, unit_nx_py, unit_nx_ny,
        unit_px_pz, unit_px_nz, unit_nx_pz, unit_nx_nz,
        unit_py_pz, unit_py_nz, unit_ny_pz, unit_ny_nz,
    ];
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        for unit_vector in unit_vectors.iter().copied() {
            let log_scale = Quaternion::from_real(f64::ln(scale));
            let lhs = (unit_vector * scale).ln();
            let rhs = log_scale + unit_vector * pi_over_two;

            assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_positive_scales_3() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    let unit_vectors = [
        unit_px_py_pz, unit_px_py_nz, unit_px_ny_pz, unit_px_ny_nz,
        unit_nx_py_pz, unit_nx_py_nz, unit_nx_ny_pz, unit_nx_ny_nz,
    ];
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    for scale in scales.iter().copied() {
        for unit_vector in unit_vectors.iter().copied() {
            let log_scale = Quaternion::from_real(f64::ln(scale));
            let lhs = (unit_vector * scale).ln();
            let rhs = log_scale + unit_vector * pi_over_two;

            assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_negative_scalars() {
    let scales = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];

    for scale in scales.iter().copied() {
        let log_abs_scale = Quaternion::from_real(f64::ln(f64::abs(scale)));
        let q_scale = Quaternion::from_real(scale);

        assert_relative_eq!(q_scale.ln(), log_abs_scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_negative_scales_1() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    let unit_vectors = [unit_x, -unit_x, unit_y, -unit_y, unit_z, -unit_z];
    let scales = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];

    for scale in scales.iter().copied() {
        for unit_vector in unit_vectors.iter().copied() {
            let log_abs_scale = Quaternion::from_real(f64::ln(f64::abs(scale)));
            let lhs = (unit_vector * scale).ln();
            let rhs = log_abs_scale + unit_vector * (-pi_over_two);

            assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_negative_scales_2() {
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

    let unit_vectors = [
        unit_px_py, unit_px_ny, unit_nx_py, unit_nx_ny,
        unit_px_pz, unit_px_nz, unit_nx_pz, unit_nx_nz,
        unit_py_pz, unit_py_nz, unit_ny_pz, unit_ny_nz,
    ];
    let scales = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];

    for scale in scales.iter().copied() {
        for unit_vector in unit_vectors.iter().copied() {
            let log_abs_scale = Quaternion::from_real(f64::ln(f64::abs(scale)));
            let lhs = (unit_vector * scale).ln();
            let rhs = log_abs_scale + unit_vector * (-pi_over_two);

            assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_unit_vectors_times_negative_scales_3() {
    let pi_over_two = f64::consts::FRAC_PI_2;

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    let unit_vectors = [
        unit_px_py_pz, unit_px_py_nz, unit_px_ny_pz, unit_px_ny_nz,
        unit_nx_py_pz, unit_nx_py_nz, unit_nx_ny_pz, unit_nx_ny_nz,
    ];
    let scales = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];

    for scale in scales.iter().copied() {
        for unit_vector in unit_vectors.iter().copied() {
            let log_abs_scale = Quaternion::from_real(f64::ln(f64::abs(scale)));
            let lhs = (unit_vector * scale).ln();
            let rhs = log_abs_scale + unit_vector * (-pi_over_two);

            assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm1() {
    let sqrt_29 = f64::sqrt(29_f64);
    let pi_over_2 = f64::consts::FRAC_PI_2;
    let scales = [
        (2_f64, 5_f64),
        (5_f64, 2_f64),
    ];
    let unit_x = Quaternion::unit_x();
    let unit_y = Quaternion::unit_y();
    let unit_z = Quaternion::unit_z();
    let unit_vectors = [
        (unit_x, unit_y), (unit_x, -unit_y), (-unit_x,  unit_y), (-unit_x, -unit_y),
        (unit_x, unit_z), (unit_x, -unit_z), (-unit_x, -unit_z), (-unit_y, -unit_z),
        (unit_y, unit_z), (unit_y, -unit_z), (-unit_y,  unit_z), (-unit_y, -unit_z),
    ];

    for unit_vector in unit_vectors.iter().copied() {
        for scale in scales.iter().copied() {
            let q = scale.0 * unit_vector.0 + scale.1 * unit_vector.1;
            let expected_s = f64::ln(sqrt_29);
            let expected_v = q.vector() * (pi_over_2 / sqrt_29);
            let expected = Quaternion::from_parts(expected_s, expected_v);
            let result = q.ln();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm2() {
    let sqrt_78 = f64::sqrt(78_f64);
    let pi_over_2 = f64::consts::FRAC_PI_2;
    let scales = [
        (2_f64, 5_f64, 7_f64),
        (2_f64, 7_f64, 5_f64),
        (7_f64, 2_f64, 5_f64),
        (5_f64, 2_f64, 7_f64),
        (2_f64, 7_f64, 5_f64),
        (7_f64, 5_f64, 2_f64),
    ];
    let unit_x = Quaternion::unit_x();
    let unit_y = Quaternion::unit_y();
    let unit_z = Quaternion::unit_z();
    let unit_vectors = [
        ( unit_x,  unit_y, unit_z), ( unit_x,  unit_y, -unit_z),
        ( unit_x, -unit_y, unit_z), ( unit_x, -unit_y, -unit_z),
        (-unit_x,  unit_y, unit_z), (-unit_x,  unit_y, -unit_z),
        (-unit_x, -unit_y, unit_z), (-unit_x, -unit_y, -unit_z),
    ];

    for unit_vector in unit_vectors.iter().copied() {
        for scale in scales.iter().copied() {
            let q = scale.0 * unit_vector.0 + scale.1 * unit_vector.1 + scale.2 * unit_vector.2;
            let expected_s = f64::ln(sqrt_78);
            let expected_v = q.vector() * (pi_over_2 / sqrt_78);
            let expected = Quaternion::from_parts(expected_s, expected_v);
            let result = q.ln();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm3() {
    let quaternions = [
        Quaternion::new( 1_f64,   2_f64,  3_f64,  4_f64),
        Quaternion::new( 9_f64,   8_f64,  0_f64,  3_f64),
        Quaternion::new( 4_f64,  -9_f64, -1_f64,  4_f64),
        Quaternion::new(-9_f64,   1_f64,  1_f64, -3_f64),
        Quaternion::new(-9_f64,   6_f64, -5_f64,  2_f64),
        Quaternion::new( 3_f64,   3_f64,  4_f64,  7_f64),
        Quaternion::new( 5_f64,  -8_f64,  3_f64,  7_f64),
        Quaternion::new( 10_f64,  9_f64,  5_f64,  0_f64),
        Quaternion::new( 6_f64,  -2_f64, -2_f64, -4_f64),
        Quaternion::new(-8_f64,   5_f64, -8_f64,  8_f64),
    ];
    let expected_logarithms = [
        Quaternion::new(1.700598690831078_f64,  0.5151902926640850_f64,  0.7727854389961275_f64,  1.030380585328170_f64),
        Quaternion::new(2.518476301206815_f64,  0.7110600262821142_f64,  0.0000000000000000_f64,  0.2666475098557928_f64),
        Quaternion::new(2.368099224197248_f64, -1.078958664784980_f64,  -0.1198842960872200_f64,  0.4795371843488798_f64),
        Quaternion::new(2.260894288524520_f64,  0.8407705796717904_f64,  0.8407705796717904_f64, -2.522311739015371_f64),
        Quaternion::new(2.491803310854168_f64,  1.794360359977052_f64,  -1.495300299980877_f64,   0.5981201199923507_f64),
        Quaternion::new(2.209420303898299_f64,  0.4307818424127402_f64,  0.5743757898836536_f64,  1.005157632296394_f64),
        Quaternion::new(2.495216293389368_f64, -0.8298267474308324_f64,  0.3111850302865622_f64,  0.7260984040019784_f64),
        Quaternion::new(2.663938084394791_f64,  0.6992937655925281_f64,  0.3884965364402934_f64,  0.0000000000000000_f64),
        Quaternion::new(2.047172281111050_f64, -0.2795354440734608_f64, -0.2795354440734608_f64, -0.5590708881469216_f64),
        Quaternion::new(2.689948676770230_f64,  0.8670210694144197_f64, -1.387233711063072_f64,   1.387233711063072_f64),
    ];

    for i in 0..quaternions.len() {
        let expected = expected_logarithms[i];
        let result = quaternions[i].ln();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_polar1() {
    let pi = f64::consts::PI;
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    let axes = [
        Unit::from_value(Vector3::unit_x()), Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()), Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()), Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(pi),
        Radians(pi / 2_f64),
        Radians(pi / 3_f64),          Radians(2_f64 * pi / 3_f64),
        Radians(pi / 4_f64),          Radians(3_f64 * pi / 4_f64),
        Radians(pi / 6_f64),          Radians(5_f64 * pi / 6_f64),
        Radians(pi / 8_f64),          Radians(3_f64 * pi / 8_f64),   Radians(5_f64 * pi / 8_f64),   Radians(7_f64 * pi / 8_f64),
        Radians(pi / 12_f64),         Radians(5_f64 * pi / 12_f64),  Radians(7_f64 * pi / 12_f64),  Radians(11_f64 * pi / 12_f64),
        Radians(pi / 16_f64),         Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),  Radians(7_f64 * pi / 16_f64),
        Radians(9_f64 * pi / 16_f64), Radians(11_f64 * pi / 16_f64), Radians(13_f64 * pi / 16_f64), Radians(15_f64 * pi / 16_f64),
    ];

    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for angle in angles.iter().copied() {
                let q = Quaternion::from_polar_decomposition(scale, angle, axis);
                let expected = Quaternion::from_parts(
                    f64::ln(f64::abs(scale)),
                    (angle.0 / 2_f64) * axis.into_inner(),
                );
                let result = q.ln();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_polar2() {
    let pi = f64::consts::PI;
    let scales = [
        -0.01_f64, -0.02_f64, -0.03_f64, -0.04_f64, -0.05_f64, -0.06_f64, -0.07_f64, -0.08_f64, -0.09_f64,
        -0.1_f64,  -0.2_f64,  -0.3_f64,  -0.4_f64,  -0.5_f64,  -0.6_f64,  -0.7_f64,  -0.8_f64,  -0.9_f64,
        -1_f64,    -2_f64,    -3_f64,    -4_f64,    -5_f64,    -6_f64,    -7_f64,    -8_f64,    -9_f64,
        -10_f64,   -20_f64,   -30_f64,   -40_f64,   -50_f64,   -60_f64,   -70_f64,   -80_f64,   -90_f64,
    ];
    let axes = [
        Unit::from_value(Vector3::unit_x()), Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()), Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()), Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(pi),
        Radians(pi / 2_f64),
        Radians(pi / 3_f64),          Radians(2_f64 * pi / 3_f64),
        Radians(pi / 4_f64),          Radians(3_f64 * pi / 4_f64),
        Radians(pi / 6_f64),          Radians(5_f64 * pi / 6_f64),
        Radians(pi / 8_f64),          Radians(3_f64 * pi / 8_f64),   Radians(5_f64 * pi / 8_f64),   Radians(7_f64 * pi / 8_f64),
        Radians(pi / 12_f64),         Radians(5_f64 * pi / 12_f64),  Radians(7_f64 * pi / 12_f64),  Radians(11_f64 * pi / 12_f64),
        Radians(pi / 16_f64),         Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),  Radians(7_f64 * pi / 16_f64),
        Radians(9_f64 * pi / 16_f64), Radians(11_f64 * pi / 16_f64), Radians(13_f64 * pi / 16_f64), Radians(15_f64 * pi / 16_f64),
    ];

    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for angle in angles.iter().copied() {
                let q = Quaternion::from_polar_decomposition(scale, angle, axis);
                let expected = Quaternion::from_parts(
                    f64::ln(f64::abs(scale)),
                    ((angle.0 / 2_f64) - pi) * axis.into_inner(),
                );
                let result = q.ln();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_approaching_principal_branch_boundary1() {
    let pi = f64::consts::PI;
    let scale = 3_f64;
    let axes = [
        Unit::from_value(Vector3::unit_x()), Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()), Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()), Unit::from_value(-Vector3::unit_z()),
    ];
    let base_angle = Radians(2_f64 * pi);
    let delta_angle = 1e-6_f64;
    for axis in axes.iter() {
        for multiplier in 1..400 {
            let angle = base_angle - Radians(multiplier as f64 * delta_angle);
            let q = Quaternion::from_polar_decomposition(scale, angle, axis);
            let expected = Quaternion::from_parts(
                f64::ln(f64::abs(scale)),
                (angle.0 / 2_f64) * axis.into_inner(),
            );
            let result = q.ln();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_approaching_principal_branch_boundary2() {
    let pi = f64::consts::PI;
    let scale = 3_f64;
    let axes = [
        Unit::from_value(Vector3::unit_x()), Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()), Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()), Unit::from_value(-Vector3::unit_z()),
    ];
    let base_angle = Radians(2_f64 * pi);
    let delta_angle = 1e-6_f64;
    for axis in axes.iter() {
        for multiplier in 1..400 {
            let angle = base_angle + Radians(multiplier as f64 * delta_angle);
            let q = Quaternion::from_polar_decomposition(scale, angle, axis);
            let expected = Quaternion::from_parts(
                f64::ln(f64::abs(scale)),
                (angle.0 / 2_f64 - 2_f64 * pi) * axis.into_inner(),
            );
            let result = q.ln();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_approaching_principal_branch_boundary3() {
    let pi = f64::consts::PI;
    let scale = 3_f64;
    let axes = [
        Unit::from_value(Vector3::unit_x()), Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()), Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()), Unit::from_value(-Vector3::unit_z()),
    ];
    let base_angle = Radians(0_f64);
    let delta_angle = 1e-4_f64;
    for axis in axes.iter() {
        for multiplier in 1..400 {
            let angle = base_angle - Radians(multiplier as f64 * delta_angle);
            let q = Quaternion::from_polar_decomposition(scale, angle, axis);
            let expected = Quaternion::from_parts(
                f64::ln(f64::abs(scale)),
                (angle.0 / 2_f64) * axis.into_inner(),
            );
            let result = q.ln();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_approaching_principal_branch_boundary4() {
    let pi = f64::consts::PI;
    let scale = 3_f64;
    let axes = [
        Unit::from_value(Vector3::unit_x()), Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()), Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()), Unit::from_value(-Vector3::unit_z()),
    ];
    let base_angle = Radians(0_f64);
    let delta_angle = 1e-4_f64;
    for axis in axes.iter() {
        for multiplier in 1..400 {
            let angle = base_angle + Radians(multiplier as f64 * delta_angle);
            let q = Quaternion::from_polar_decomposition(scale, angle, axis);
            let expected = Quaternion::from_parts(
                f64::ln(f64::abs(scale)),
                (angle.0 / 2_f64) * axis.into_inner(),
            );
            let result = q.ln();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        }
    }
}
