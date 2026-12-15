use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[test]
fn test_try_inverse_zero() {
    let zero: DualQuaternion<f64> = DualQuaternion::zero();

    assert_eq!(zero.try_inverse(), None);
}

#[test]
fn test_try_inverse_identity() {
    let identity: DualQuaternion<f64> = DualQuaternion::identity();

    assert_eq!(identity.try_inverse(), Some(identity));
    assert_eq!((-identity).try_inverse(), Some(-identity));
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_unit_real_only_dual_quaternions() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_eq!(unit_rs.try_inverse(), Some( unit_rs));
    assert_eq!(unit_rx.try_inverse(), Some(-unit_rx));
    assert_eq!(unit_ry.try_inverse(), Some(-unit_ry));
    assert_eq!(unit_rz.try_inverse(), Some(-unit_rz));

    assert_eq!((-unit_rs).try_inverse(), Some(-unit_rs));
    assert_eq!((-unit_rx).try_inverse(), Some( unit_rx));
    assert_eq!((-unit_ry).try_inverse(), Some( unit_ry));
    assert_eq!((-unit_rz).try_inverse(), Some( unit_rz));
}

#[test]
fn test_try_inverse_unit_ds() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();

    assert_eq!(unit_ds.try_inverse(), None);
}

#[test]
fn test_try_inverse_unit_dx() {
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();

    assert_eq!(unit_dx.try_inverse(), None);
}

#[test]
fn test_try_inverse_unit_dy() {
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();

    assert_eq!(unit_dy.try_inverse(), None);
}

#[test]
fn test_try_inverse_unit_dz() {
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!(unit_dz.try_inverse(), None);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_translation_unit_duals() {
    let qq_unit_ds: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64),
        Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64),
    );
    let qq_unit_dx: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64),
        Quaternion::new(0_f64, 1_f64, 0_f64, 0_f64),
    );
    let qq_unit_dy: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64),
        Quaternion::new(0_f64, 0_f64, 1_f64, 0_f64),
    );
    let qq_unit_dz: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 0_f64, 0_f64, 0_f64),
        Quaternion::new(0_f64, 0_f64, 0_f64, 1_f64),
    );

    let expected_unit_ds: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new( 1_f64, 0_f64, 0_f64, 0_f64),
        Quaternion::new(-1_f64, 0_f64, 0_f64, 0_f64),
    );
    let expected_unit_dx: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new(1_f64,  0_f64, 0_f64, 0_f64),
        Quaternion::new(0_f64, -1_f64, 0_f64, 0_f64),
    );
    let expected_unit_dy: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 0_f64,  0_f64, 0_f64),
        Quaternion::new(0_f64, 0_f64, -1_f64, 0_f64),
    );
    let expected_unit_dz: DualQuaternion<f64> = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 0_f64, 0_f64,  0_f64),
        Quaternion::new(0_f64, 0_f64, 0_f64, -1_f64),
    );

    assert_eq!(qq_unit_ds.try_inverse(), Some(expected_unit_ds));
    assert_eq!(qq_unit_dx.try_inverse(), Some(expected_unit_dx));
    assert_eq!(qq_unit_dy.try_inverse(), Some(expected_unit_dy));
    assert_eq!(qq_unit_dz.try_inverse(), Some(expected_unit_dz));

    assert_eq!((-qq_unit_ds).try_inverse(), Some(-expected_unit_ds));
    assert_eq!((-qq_unit_dx).try_inverse(), Some(-expected_unit_dx));
    assert_eq!((-qq_unit_dy).try_inverse(), Some(-expected_unit_dy));
    assert_eq!((-qq_unit_dz).try_inverse(), Some(-expected_unit_dz));
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_translations_unit_axes1() {
    let axes = [
        Unit::from_value(Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let distances = [
        0.001_f64, 0.002_f64, 0.003_f64, 0.004_f64, 0.005_f64, 0.006_f64, 0.007_f64, 0.008_f64, 0.009_f64,
        0.01_f64,  0.02_f64,  0.03_f64,  0.04_f64,  0.05_f64,  0.06_f64,  0.07_f64,  0.08_f64,  0.09_f64,
        0.1_f64,   0.2_f64,   0.3_f64,   0.4_f64,   0.5_f64,   0.6_f64,   0.7_f64,   0.8_f64,   0.9_f64,
        1_f64,     2_f64,     3_f64,     4_f64,     5_f64,     6_f64,     7_f64,     8_f64,     9_f64,
        10_f64,    20_f64,    30_f64,    40_f64,    50_f64,    60_f64,    70_f64,    80_f64,    90_f64,
        100_f64,   200_f64,   300_f64,   400_f64,   500_f64,   600_f64,   700_f64,   800_f64,   900_f64,
        1000_f64,  2000_f64,  3000_f64,  4000_f64,  5000_f64,  6000_f64,  7000_f64,  8000_f64,  9000_f64,
    ];
    let identity = DualQuaternion::identity();

    for axis in axes.iter() {
        for distance in distances.iter().copied() {
            let dual_quaternion = DualQuaternion::from_parts(
                Quaternion::unit_s(),
                Quaternion::from_pure(distance * axis.into_inner()),
            );
            let expected = DualQuaternion::from_parts(
                Quaternion::unit_s(),
                Quaternion::from_pure(-distance * axis.into_inner()),
            );
            let result = dual_quaternion.try_inverse().unwrap();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_translations_unit_axes2() {
    let axes = [
        Unit::from_value(Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let distances = [
        -0.001_f64, -0.002_f64, -0.003_f64, -0.004_f64, -0.005_f64, -0.006_f64, -0.007_f64, -0.008_f64, -0.009_f64,
        -0.01_f64,  -0.02_f64,  -0.03_f64,  -0.04_f64,  -0.05_f64,  -0.06_f64,  -0.07_f64,  -0.08_f64,  -0.09_f64,
        -0.1_f64,   -0.2_f64,   -0.3_f64,   -0.4_f64,   -0.5_f64,   -0.6_f64,   -0.7_f64,   -0.8_f64,   -0.9_f64,
        -1_f64,     -2_f64,     -3_f64,     -4_f64,     -5_f64,     -6_f64,     -7_f64,     -8_f64,     -9_f64,
        -10_f64,    -20_f64,    -30_f64,    -40_f64,    -50_f64,    -60_f64,    -70_f64,    -80_f64,    -90_f64,
        -100_f64,   -200_f64,   -300_f64,   -400_f64,   -500_f64,   -600_f64,   -700_f64,   -800_f64,   -900_f64,
        -1000_f64,  -2000_f64,  -3000_f64,  -4000_f64,  -5000_f64,  -6000_f64,  -7000_f64,  -8000_f64,  -9000_f64,
    ];
    let identity = DualQuaternion::identity();

    for axis in axes.iter() {
        for distance in distances.iter().copied() {
            let dual_quaternion = DualQuaternion::from_parts(
                Quaternion::unit_s(),
                Quaternion::from_pure(distance * axis.into_inner()),
            );
            let expected = DualQuaternion::from_parts(
                Quaternion::unit_s(),
                Quaternion::from_pure(-distance * axis.into_inner()),
            );
            let result = dual_quaternion.try_inverse().unwrap();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rotations_unit_axes() {
    let pi = f64::consts::PI;
    let axes = [
        Unit::from_value(Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(0_f64),
        Radians(pi / 16_f64),          Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 16_f64),  Radians(9_f64 * pi / 16_f64),  Radians(11_f64 * pi / 16_f64),
        Radians(13_f64 * pi / 16_f64), Radians(15_f64 * pi / 16_f64),
        Radians(pi / 12_f64),          Radians(5_f64 * pi / 12_f64),  Radians(7_f64 * pi / 12_f64),
        Radians(11_f64 * pi / 12_f64),
        Radians(pi / 8_f64),           Radians(3_f64 * pi / 8_f64),   Radians(5_f64 * pi / 8_f64),
        Radians(7_f64 * pi / 8_f64),
        Radians(pi / 6_f64),           Radians(5_f64 * pi / 6_f64),
        Radians(pi / 4_f64),           Radians(3_f64 * pi / 4_f64),
        Radians(pi / 3_f64),           Radians(2_f64 * pi / 3_f64),
        Radians(pi / 2_f64),
        Radians(pi),
    ];
    let identity = DualQuaternion::identity();

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            let dual_quaternion = DualQuaternion::from_axis_angle(axis, angle);
            let expected = DualQuaternion::from_axis_angle(axis, -angle);
            let result = dual_quaternion.try_inverse().unwrap();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_screw_unit_axes_unit_distance() {
    let pi = f64::consts::PI;
    let axes = [
        Unit::from_value(Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(0_f64),
        Radians(pi / 16_f64),          Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 16_f64),  Radians(9_f64 * pi / 16_f64),  Radians(11_f64 * pi / 16_f64),
        Radians(13_f64 * pi / 16_f64), Radians(15_f64 * pi / 16_f64),
        Radians(pi / 12_f64),          Radians(5_f64 * pi / 12_f64),  Radians(7_f64 * pi / 12_f64),
        Radians(11_f64 * pi / 12_f64),
        Radians(pi / 8_f64),           Radians(3_f64 * pi / 8_f64),   Radians(5_f64 * pi / 8_f64),
        Radians(7_f64 * pi / 8_f64),
        Radians(pi / 6_f64),           Radians(5_f64 * pi / 6_f64),
        Radians(pi / 4_f64),           Radians(3_f64 * pi / 4_f64),
        Radians(pi / 3_f64),           Radians(2_f64 * pi / 3_f64),
        Radians(pi / 2_f64),
        Radians(pi),
    ];
    let identity = DualQuaternion::identity();

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            let translation = axis.into_inner();
            let dual_quaternion = DualQuaternion::from_axis_angle_translation(axis, angle, &translation);
            let expected = DualQuaternion::from_axis_angle_translation(axis, -angle, &(-translation));
            let result = dual_quaternion.try_inverse().unwrap();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_screw_unit_axes_non_unit_distance1() {
    let pi = f64::consts::PI;
    let axes = [
        Unit::from_value(Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(0_f64),
        Radians(pi / 16_f64),          Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 16_f64),  Radians(9_f64 * pi / 16_f64),  Radians(11_f64 * pi / 16_f64),
        Radians(13_f64 * pi / 16_f64), Radians(15_f64 * pi / 16_f64),
        Radians(pi / 12_f64),          Radians(5_f64 * pi / 12_f64),  Radians(7_f64 * pi / 12_f64),
        Radians(11_f64 * pi / 12_f64),
        Radians(pi / 8_f64),           Radians(3_f64 * pi / 8_f64),   Radians(5_f64 * pi / 8_f64),
        Radians(7_f64 * pi / 8_f64),
        Radians(pi / 6_f64),           Radians(5_f64 * pi / 6_f64),
        Radians(pi / 4_f64),           Radians(3_f64 * pi / 4_f64),
        Radians(pi / 3_f64),           Radians(2_f64 * pi / 3_f64),
        Radians(pi / 2_f64),
        Radians(pi),
    ];
    let distances = [
        0.001_f64, 0.002_f64, 0.003_f64, 0.004_f64, 0.005_f64, 0.006_f64, 0.007_f64, 0.008_f64, 0.009_f64,
        0.01_f64,  0.02_f64,  0.03_f64,  0.04_f64,  0.05_f64,  0.06_f64,  0.07_f64,  0.08_f64,  0.09_f64,
        0.1_f64,   0.2_f64,   0.3_f64,   0.4_f64,   0.5_f64,   0.6_f64,   0.7_f64,   0.8_f64,   0.9_f64,
        1_f64,     2_f64,     3_f64,     4_f64,     5_f64,     6_f64,     7_f64,     8_f64,     9_f64,
        10_f64,    20_f64,    30_f64,    40_f64,    50_f64,    60_f64,    70_f64,    80_f64,    90_f64,
        100_f64,   200_f64,   300_f64,   400_f64,   500_f64,   600_f64,   700_f64,   800_f64,   900_f64,
        1000_f64,  2000_f64,  3000_f64,  4000_f64,  5000_f64,  6000_f64,  7000_f64,  8000_f64,  9000_f64,
    ];
    let identity = DualQuaternion::identity();

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            for distance in distances.iter().copied() {
                let translation = distance * axis.into_inner();
                let dual_quaternion = DualQuaternion::from_axis_angle_translation(axis, angle, &translation);
                let expected = DualQuaternion::from_axis_angle_translation(axis, -angle, &(-translation));
                let result = dual_quaternion.try_inverse().unwrap();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_screw_unit_axes_non_unit_distance2() {
    let pi = f64::consts::PI;
    let axes = [
        Unit::from_value(Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value(Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value(Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ];
    let angles = [
        Radians(0_f64),
        Radians(pi / 16_f64),          Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 16_f64),  Radians(9_f64 * pi / 16_f64),  Radians(11_f64 * pi / 16_f64),
        Radians(13_f64 * pi / 16_f64), Radians(15_f64 * pi / 16_f64),
        Radians(pi / 12_f64),          Radians(5_f64 * pi / 12_f64),  Radians(7_f64 * pi / 12_f64),
        Radians(11_f64 * pi / 12_f64),
        Radians(pi / 8_f64),           Radians(3_f64 * pi / 8_f64),   Radians(5_f64 * pi / 8_f64),
        Radians(7_f64 * pi / 8_f64),
        Radians(pi / 6_f64),           Radians(5_f64 * pi / 6_f64),
        Radians(pi / 4_f64),           Radians(3_f64 * pi / 4_f64),
        Radians(pi / 3_f64),           Radians(2_f64 * pi / 3_f64),
        Radians(pi / 2_f64),
        Radians(pi),
    ];
    let distances = [
        -0.001_f64, -0.002_f64, -0.003_f64, -0.004_f64, -0.005_f64, -0.006_f64, -0.007_f64, -0.008_f64, -0.009_f64,
        -0.01_f64,  -0.02_f64,  -0.03_f64,  -0.04_f64,  -0.05_f64,  -0.06_f64,  -0.07_f64,  -0.08_f64,  -0.09_f64,
        -0.1_f64,   -0.2_f64,   -0.3_f64,   -0.4_f64,   -0.5_f64,   -0.6_f64,   -0.7_f64,   -0.8_f64,   -0.9_f64,
        -1_f64,     -2_f64,     -3_f64,     -4_f64,     -5_f64,     -6_f64,     -7_f64,     -8_f64,     -9_f64,
        -10_f64,    -20_f64,    -30_f64,    -40_f64,    -50_f64,    -60_f64,    -70_f64,    -80_f64,    -90_f64,
        -100_f64,   -200_f64,   -300_f64,   -400_f64,   -500_f64,   -600_f64,   -700_f64,   -800_f64,   -900_f64,
        -1000_f64,  -2000_f64,  -3000_f64,  -4000_f64,  -5000_f64,  -6000_f64,  -7000_f64,  -8000_f64,  -9000_f64,
    ];
    let identity = DualQuaternion::identity();

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            for distance in distances.iter().copied() {
                let translation = distance * axis.into_inner();
                let dual_quaternion = DualQuaternion::from_axis_angle_translation(axis, angle, &translation);
                let expected = DualQuaternion::from_axis_angle_translation(axis, -angle, &(-translation));
                let result = dual_quaternion.try_inverse().unwrap();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
                assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular1() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
        Quaternion::new(5_f64, 6_f64, 7_f64, 8_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(1_f64 / 30_f64, -2_f64 / 30_f64, -3_f64 / 30_f64, -4_f64 / 30_f64),
        Quaternion::new(1_f64 / 90_f64, 10_f64 / 90_f64, 21_f64 / 90_f64, 32_f64 / 90_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular2() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(4_f64, 3_f64, 2_f64, 1_f64),
        Quaternion::new(8_f64, 7_f64, 6_f64, 5_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(4_f64 / 30_f64, -3_f64 / 30_f64, -2_f64 / 30_f64, -1_f64 / 30_f64),
        Quaternion::new(-32_f64 / 90_f64, 21_f64 / 90_f64, 10_f64 / 90_f64, -1_f64 / 90_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular3() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-8_f64, 6_f64,  -10_f64,  15_f64),
        Quaternion::new( 6_f64, 13_f64,  16_f64, -1_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(-8_f64 / 425_f64, -6_f64 / 425_f64, 10_f64 / 425_f64, -15_f64 / 425_f64),
        Quaternion::new(46_f64 / 36125_f64, -1453_f64 / 36125_f64, -780_f64 / 36125_f64, -785_f64 / 36125_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular4() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-7_f64,  -4_f64, 15_f64, -5_f64),
        Quaternion::new( 18_f64, -1_f64, 2_f64,   10_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(-1_f64 / 45_f64, 4_f64 / 315_f64, -1_f64 / 21_f64, 1_f64 / 63_f64),
        Quaternion::new(3682_f64 / 99225_f64, 1451_f64 / 99225_f64, -4890_f64 / 99225_f64, -1730_f64 / 99225_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular5() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-2_f64, 8_f64,  19_f64, -1_f64),
        Quaternion::new( 9_f64, 6_f64, -10_f64,  12_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(-2_f64 / 430_f64, -8_f64 / 430_f64, -19_f64 / 430_f64, 1_f64 / 430_f64),
        Quaternion::new(37_f64 / 2150_f64, -62_f64 / 2150_f64, -26_f64 / 2150_f64, -56_f64 / 2150_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular6() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-6_f64, 7_f64, 5_f64,  0_f64),
        Quaternion::new(-7_f64, 3_f64, 17_f64, 16_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(-6_f64 / 110_f64, -7_f64 / 110_f64, -5_f64 / 110_f64, 0_f64),
        Quaternion::new(503_f64 / 6050_f64, 871_f64 / 6050_f64, -195_f64 / 6050_f64, -880_f64 / 6050_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular7() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(2_f64, 9_f64,  -5_f64, -1_f64),
        Quaternion::new(8_f64, 19_f64,  8_f64,  8_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(2_f64 / 111_f64, -9_f64 / 111_f64, 5_f64 / 111_f64, 1_f64 / 111_f64),
        Quaternion::new(332_f64 / 12321_f64, 393_f64 / 12321_f64, -2278_f64 / 12321_f64, -1166_f64 / 12321_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_try_inverse_rectangular8() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(8_f64,   4_f64, 4_f64, 15_f64),
        Quaternion::new(15_f64, -9_f64, 3_f64, 10_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(8_f64 / 321_f64,     -4_f64 / 321_f64,      -4_f64 / 321_f64,     -15_f64 / 321_f64),
        Quaternion::new(293_f64 / 34347_f64,  1619_f64 / 34347_f64,  335_f64 / 34347_f64,  1390_f64 / 34347_f64),
    );
    let result = dual_quaternion.try_inverse().unwrap();
    let identity = DualQuaternion::identity();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(expected * dual_quaternion, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * expected, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(result * dual_quaternion,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(dual_quaternion * result,   identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
