use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Normed,
    Quaternion,
    Vector3,
};

#[test]
fn test_norm_unit_scalar() {
    let unit_s = Quaternion::<f64>::unit_s();

    assert_eq!(unit_s.norm(), 1_f64);
    assert_eq!((-unit_s).norm(), 1_f64);
}

#[test]
fn test_norm_unit_axis_quaternions_should_have_unit_norms() {
    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    assert_eq!(unit_x.norm(), 1_f64);
    assert_eq!(unit_y.norm(), 1_f64);
    assert_eq!(unit_z.norm(), 1_f64);

    assert_eq!((-unit_x).norm(), 1_f64);
    assert_eq!((-unit_y).norm(), 1_f64);
    assert_eq!((-unit_z).norm(), 1_f64);
}

#[test]
fn test_norm_sum_of_unit_axes_normalized1() {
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

    assert_relative_eq!(unit_px_py.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(unit_px_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(unit_py_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_py_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_ny_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_ny_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_norm_sum_of_unit_axes_normalized2() {
    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    assert_relative_eq!(unit_px_py_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_py_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny_pz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny_nz.norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_norm_sum_of_unit_axes1() {
    let unit_px_py = Quaternion::new(0_f64,  1_f64,  1_f64, 0_f64);
    let unit_px_ny = Quaternion::new(0_f64,  1_f64, -1_f64, 0_f64);
    let unit_nx_py = Quaternion::new(0_f64, -1_f64,  1_f64, 0_f64);
    let unit_nx_ny = Quaternion::new(0_f64, -1_f64, -1_f64, 0_f64);

    let unit_px_pz = Quaternion::new(0_f64,  1_f64, 0_f64,  1_f64);
    let unit_px_nz = Quaternion::new(0_f64,  1_f64, 0_f64, -1_f64);
    let unit_nx_pz = Quaternion::new(0_f64, -1_f64, 0_f64,  1_f64);
    let unit_nx_nz = Quaternion::new(0_f64, -1_f64, 0_f64, -1_f64);

    let unit_py_pz = Quaternion::new(0_f64, 0_f64,  1_f64,  1_f64);
    let unit_py_nz = Quaternion::new(0_f64, 0_f64,  1_f64, -1_f64);
    let unit_ny_pz = Quaternion::new(0_f64, 0_f64, -1_f64,  1_f64);
    let unit_ny_nz = Quaternion::new(0_f64, 0_f64, -1_f64, -1_f64);

    assert_relative_eq!(unit_px_py.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(unit_px_pz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_nz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_pz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_nz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    assert_relative_eq!(unit_py_pz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_py_nz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_ny_pz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_ny_nz.norm(), f64::sqrt(2_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_norm_sum_of_unit_axes2() {
    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64);
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64);
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64);
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64);
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64);
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64);
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64);
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64);

    assert_relative_eq!(unit_px_py_pz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_py_nz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny_pz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_px_ny_nz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py_pz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_py_nz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny_pz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(unit_nx_ny_nz.norm(), f64::sqrt(3_f64), abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_norm_scaled_unit_axis_quaternions() {
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    let unit_x = Quaternion::<f64>::unit_x();
    let unit_y = Quaternion::<f64>::unit_y();
    let unit_z = Quaternion::<f64>::unit_z();

    for scale in scales.iter().copied() {
        assert_eq!((scale * unit_x).norm(), scale);
        assert_eq!((scale * unit_y).norm(), scale);
        assert_eq!((scale * unit_z).norm(), scale);

        assert_eq!((-scale * unit_x).norm(), scale);
        assert_eq!((-scale * unit_y).norm(), scale);
        assert_eq!((-scale * unit_z).norm(), scale);
    }
}

#[test]
fn test_norm_scaled_sum_of_unit_axes_normalized1() {
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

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

    for scale in scales.iter().copied() {
        assert_relative_eq!((scale * unit_px_py).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_px_ny).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_py).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_ny).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

        assert_relative_eq!((scale * unit_px_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_px_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

        assert_relative_eq!((scale * unit_py_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_py_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_ny_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_ny_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_norm_scaled_sum_of_unit_axes_normalized2() {
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];

    let unit_px_py_pz = Quaternion::new(0_f64,  1_f64,  1_f64,  1_f64).normalize();
    let unit_px_py_nz = Quaternion::new(0_f64,  1_f64,  1_f64, -1_f64).normalize();
    let unit_px_ny_pz = Quaternion::new(0_f64,  1_f64, -1_f64,  1_f64).normalize();
    let unit_px_ny_nz = Quaternion::new(0_f64,  1_f64, -1_f64, -1_f64).normalize();
    let unit_nx_py_pz = Quaternion::new(0_f64, -1_f64,  1_f64,  1_f64).normalize();
    let unit_nx_py_nz = Quaternion::new(0_f64, -1_f64,  1_f64, -1_f64).normalize();
    let unit_nx_ny_pz = Quaternion::new(0_f64, -1_f64, -1_f64,  1_f64).normalize();
    let unit_nx_ny_nz = Quaternion::new(0_f64, -1_f64, -1_f64, -1_f64).normalize();

    for scale in scales.iter().copied() {
        assert_relative_eq!((scale * unit_px_py_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_px_py_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_px_ny_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_px_ny_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_py_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_py_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_ny_pz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        assert_relative_eq!((scale * unit_nx_ny_nz).norm(), scale, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_modulus() {
    let q = Quaternion::from_parts(3_f64, Vector3::new(34.8_f64, 75.1939_f64, 1.0366_f64));
    let result = q.modulus_squared();
    let expected = 6875.23713677_f64;

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_normalized() {
    let q = Quaternion::from_parts(3_f64, Vector3::new(34.8_f64, 75.1939_f64, 1.0366_f64));
    let result = q.normalize().modulus();
    let expected = 1_f64;

    assert_eq!(result, expected);
}
