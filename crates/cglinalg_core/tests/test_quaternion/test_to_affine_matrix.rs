use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix4x4,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation01() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         0_f64, 1_f64, 0_f64, 0_f64,
        -1_f64, 0_f64, 0_f64, 0_f64,
         0_f64, 0_f64, 1_f64, 0_f64,
         0_f64, 0_f64, 0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation02() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        0_f64, 0_f64, -1_f64, 0_f64,
        0_f64, 1_f64,  0_f64, 0_f64,
        1_f64, 0_f64,  0_f64, 0_f64,
        0_f64, 0_f64,  0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation03() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 1_f64, 0_f64,
        0_f64, -1_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation04() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        0_f64, -1_f64, 0_f64, 0_f64,
        1_f64,  0_f64, 0_f64, 0_f64,
        0_f64,  0_f64, 1_f64, 0_f64,
        0_f64,  0_f64, 0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation05() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         0_f64, 0_f64, 1_f64, 0_f64,
         0_f64, 1_f64, 0_f64, 0_f64,
        -1_f64, 0_f64, 0_f64, 0_f64,
         0_f64, 0_f64, 0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation06() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,  0_f64, 0_f64,
        0_f64, 0_f64, -1_f64, 0_f64,
        0_f64, 1_f64,  0_f64, 0_f64,
        0_f64, 0_f64,  0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation07() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
         0_f64,                    0_f64,                    1_f64, 0_f64,
         0_f64,                    0_f64,                    0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation08() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                    1_f64,  0_f64,                    0_f64,
        1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,                    0_f64,  0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation09() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64,                    0_f64,                    0_f64,
        0_f64,  1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64,  0_f64,                    0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation10() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
        0_f64,                     0_f64,                    1_f64, 0_f64,
        0_f64,                     0_f64,                    0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation11() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    1_f64, 0_f64,                    0_f64,
        -1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
         0_f64,                    0_f64, 0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation12() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,                     0_f64,                    0_f64,
        0_f64, 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64,
        0_f64, 0_f64,                     0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation13() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
          1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
         -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64, 0_f64,
          0_f64,                    0_f64,                    1_f64, 0_f64,
          0_f64,                    0_f64,                    0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation14() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64,                    1_f64,  0_f64,                    0_f64,
        f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64,            0_f64,
        0_f64,                    0_f64,  0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation15() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64,  0_f64,                    0_f64,                    0_f64,
        0_f64,  1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64,
        0_f64,  0_f64,                    0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation16() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
        f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64, 0_f64,
        0_f64,                     0_f64,                    1_f64, 0_f64,
        0_f64,                     0_f64,                    0_f64, 1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation17() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
         1_f64 / 2_f64,            0_f64, f64::sqrt(3_f64) / 2_f64, 0_f64,
         0_f64,                    1_f64, 0_f64,                    0_f64,
        -f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64,            0_f64,
         0_f64,                    0_f64, 0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_rotation18() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let quaternion = Quaternion::from_axis_angle(&axis, angle);
    let expected = Matrix4x4::new(
        1_f64, 0_f64,                     0_f64,                    0_f64,
        0_f64, 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64,
        0_f64, f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64,
        0_f64, 0_f64,                     0_f64,                    1_f64,
    );
    let result = quaternion.to_affine_matrix();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation01() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
             0_f64, 1_f64, 0_f64, 0_f64,
            -1_f64, 0_f64, 0_f64, 0_f64,
             0_f64, 0_f64, 1_f64, 0_f64,
             0_f64, 0_f64, 0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation02() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            0_f64, 0_f64, -1_f64, 0_f64,
            0_f64, 1_f64,  0_f64, 0_f64,
            1_f64, 0_f64,  0_f64, 0_f64,
            0_f64, 0_f64,  0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation03() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64,  0_f64, 0_f64, 0_f64,
            0_f64,  0_f64, 1_f64, 0_f64,
            0_f64, -1_f64, 0_f64, 0_f64,
            0_f64,  0_f64, 0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation04() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            0_f64, -1_f64, 0_f64, 0_f64,
            1_f64,  0_f64, 0_f64, 0_f64,
            0_f64,  0_f64, 1_f64, 0_f64,
            0_f64,  0_f64, 0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation05() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
             0_f64, 0_f64, 1_f64, 0_f64,
             0_f64, 1_f64, 0_f64, 0_f64,
            -1_f64, 0_f64, 0_f64, 0_f64,
             0_f64, 0_f64, 0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation06() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_2);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64, 0_f64,  0_f64, 0_f64,
            0_f64, 0_f64, -1_f64, 0_f64,
            0_f64, 1_f64,  0_f64, 0_f64,
            0_f64, 0_f64,  0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation07() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
             1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
            -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
             0_f64,                    0_f64,                    1_f64, 0_f64,
             0_f64,                    0_f64,                    0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation08() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64,
            0_f64,                    1_f64,  0_f64,                    0_f64,
            1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64), 0_f64,
            0_f64,                    0_f64,  0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation09() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64,  0_f64,                    0_f64,                    0_f64,
            0_f64,  1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
            0_f64, -1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64,
            0_f64,  0_f64,                    0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation10() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
            1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64,
            0_f64,                     0_f64,                    1_f64, 0_f64,
            0_f64,                     0_f64,                    0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation11() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
             1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
             0_f64,                    1_f64, 0_f64,                    0_f64,
            -1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64,
             0_f64,                    0_f64, 0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation12() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_4);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64, 0_f64,                     0_f64,                    0_f64,
            0_f64, 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64,
            0_f64, 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64,
            0_f64, 0_f64,                     0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation13() {
    let axis = Unit::from_value(Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
             1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
            -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64, 0_f64,
             0_f64,                    0_f64,                    1_f64, 0_f64,
             0_f64,                    0_f64,                    0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation14() {
    let axis = Unit::from_value(Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64, 0_f64,
            0_f64,                    1_f64,  0_f64,                    0_f64,
            f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64,            0_f64,
            0_f64,                    0_f64,  0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation15() {
    let axis = Unit::from_value(Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64,  0_f64,                    0_f64,                    0_f64,
            0_f64,  1_f64 / 2_f64,            f64::sqrt(3_f64) / 2_f64, 0_f64,
            0_f64, -f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64,            0_f64,
            0_f64,  0_f64,                    0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation16() {
    let axis = Unit::from_value(-Vector3::unit_z());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64, 0_f64,
            f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64, 0_f64,
            0_f64,                     0_f64,                    1_f64, 0_f64,
            0_f64,                     0_f64,                    0_f64, 1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation17() {
    let axis = Unit::from_value(-Vector3::unit_y());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
             1_f64 / 2_f64,            0_f64, f64::sqrt(3_f64) / 2_f64, 0_f64,
             0_f64,                    1_f64, 0_f64,                    0_f64,
            -f64::sqrt(3_f64) / 2_f64, 0_f64, 1_f64 / 2_f64,            0_f64,
             0_f64,                    0_f64, 0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[rustfmt::skip]
#[test]
fn test_to_affine_matrix_scaled_rotation18() {
    let axis = Unit::from_value(-Vector3::unit_x());
    let angle = Radians(f64::consts::FRAC_PI_3);
    let scales = [
        0.01_f64, 0.02_f64, 0.03_f64, 0.04_f64, 0.05_f64, 0.06_f64, 0.07_f64, 0.08_f64, 0.09_f64,
        0.1_f64,  0.2_f64,  0.3_f64,  0.4_f64,  0.5_f64,  0.6_f64,  0.7_f64,  0.8_f64,  0.9_f64,
        1_f64,    2_f64,    3_f64,    4_f64,    5_f64,    6_f64,    7_f64,    8_f64,    9_f64,
        10_f64,   20_f64,   30_f64,   40_f64,   50_f64,   60_f64,   70_f64,   80_f64,   90_f64,
    ];
    for scale in scales.iter().copied() {
        let quaternion = Quaternion::from_polar_decomposition(scale, angle, &axis);
        let expected = Matrix4x4::new(
            1_f64, 0_f64,                     0_f64,                    0_f64,
            0_f64, 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64,
            0_f64, f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64,
            0_f64, 0_f64,                     0_f64,                    1_f64,
        );
        let result = quaternion.to_affine_matrix();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}
