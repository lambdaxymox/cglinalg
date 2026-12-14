use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Normed,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_exp_unit_vectors() {
    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    assert_relative_eq!(  unit_x.exp().ln(),   unit_x, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_x).exp().ln(), -unit_x, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(  unit_y.exp().ln(),   unit_y, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_y).exp().ln(), -unit_y, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(  unit_z.exp().ln(),   unit_z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!((-unit_z).exp().ln(), -unit_z, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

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

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_exp_polar1() {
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
                let log_scale = Quaternion::from_real(f64::ln(f64::abs(scale)));
                let axis_times_angle = Quaternion::from_pure(axis.into_inner() * angle.0);
                let expected = log_scale + axis_times_angle;
                let result = expected.exp().ln();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_logarithm_exp_polar2() {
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
        // Radians(pi),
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
                let log_scale = Quaternion::from_real(f64::ln(f64::abs(scale)));
                let axis_times_angle = Quaternion::from_pure(axis.into_inner() * angle.0);
                let expected = log_scale + axis_times_angle;
                let result = expected.exp().ln();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}
