use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[test]
fn test_is_invertible_zero() {
    let zero: DualQuaternion<f64> = DualQuaternion::zero();

    assert!(!zero.is_invertible());
}

#[test]
fn test_is_invertible_identity() {
    let identity: DualQuaternion<f64> = DualQuaternion::identity();

    assert!(identity.is_invertible());
    assert!((-identity).is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_unit_real_only_dual_quaternions() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert!(unit_rs.is_invertible());
    assert!(unit_rx.is_invertible());
    assert!(unit_ry.is_invertible());
    assert!(unit_rz.is_invertible());

    assert!((-unit_rs).is_invertible());
    assert!((-unit_rx).is_invertible());
    assert!((-unit_ry).is_invertible());
    assert!((-unit_rz).is_invertible());
}

#[test]
fn test_is_invertible_unit_ds() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();

    assert!(!unit_ds.is_invertible());
}

#[test]
fn test_is_invertible_unit_dx() {
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();

    assert!(!unit_dx.is_invertible());
}

#[test]
fn test_is_invertible_unit_dy() {
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();

    assert!(!unit_dy.is_invertible());
}

#[test]
fn test_is_invertible_unit_dz() {
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert!(!unit_dz.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_translation_unit_duals() {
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

    assert!(qq_unit_ds.is_invertible());
    assert!(qq_unit_dx.is_invertible());
    assert!(qq_unit_dy.is_invertible());
    assert!(qq_unit_dz.is_invertible());

    assert!((-qq_unit_ds).is_invertible());
    assert!((-qq_unit_dx).is_invertible());
    assert!((-qq_unit_dy).is_invertible());
    assert!((-qq_unit_dz).is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_translations_unit_axes1() {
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

    for axis in axes.iter() {
        for distance in distances.iter().copied() {
            let dual_quaternion = DualQuaternion::from_parts(
                Quaternion::unit_s(),
                Quaternion::from_pure(distance * axis.into_inner()),
            );

            assert!(dual_quaternion.is_invertible());
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_translations_unit_axes2() {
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

    for axis in axes.iter() {
        for distance in distances.iter().copied() {
            let dual_quaternion = DualQuaternion::from_parts(
                Quaternion::unit_s(),
                Quaternion::from_pure(distance * axis.into_inner()),
            );

            assert!(dual_quaternion.is_invertible());
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rotations_unit_axes() {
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

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            let dual_quaternion = DualQuaternion::from_axis_angle(axis, angle);

            assert!(dual_quaternion.is_invertible());
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_screw_unit_axes_unit_distance() {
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

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            let translation = axis.into_inner();
            let dual_quaternion = DualQuaternion::from_axis_angle_translation(axis, angle, &translation);

            assert!(dual_quaternion.is_invertible());
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_screw_unit_axes_non_unit_distance1() {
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

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            for distance in distances.iter().copied() {
                let translation = distance * axis.into_inner();
                let dual_quaternion = DualQuaternion::from_axis_angle_translation(axis, angle, &translation);

                assert!(dual_quaternion.is_invertible());
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_screw_unit_axes_non_unit_distance2() {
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

    for axis in axes.iter() {
        for angle in angles.iter().copied() {
            for distance in distances.iter().copied() {
                let translation = distance * axis.into_inner();
                let dual_quaternion = DualQuaternion::from_axis_angle_translation(axis, angle, &translation);

                assert!(dual_quaternion.is_invertible());
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular1() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
        Quaternion::new(5_f64, 6_f64, 7_f64, 8_f64),
    );

    assert!(dual_quaternion.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular2() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(4_f64, 3_f64, 2_f64, 1_f64),
        Quaternion::new(8_f64, 7_f64, 6_f64, 5_f64),
    );

    assert!(dual_quaternion.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular3() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-8_f64, 6_f64,  -10_f64,  15_f64),
        Quaternion::new( 6_f64, 13_f64,  16_f64, -1_f64),
    );

    assert!(dual_quaternion.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular4() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-7_f64,  -4_f64, 15_f64, -5_f64),
        Quaternion::new( 18_f64, -1_f64, 2_f64,   10_f64),
    );

    assert!(dual_quaternion.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular5() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-2_f64, 8_f64,  19_f64, -1_f64),
        Quaternion::new( 9_f64, 6_f64, -10_f64,  12_f64),
    );

    assert!(dual_quaternion.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular6() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(-6_f64, 7_f64, 5_f64,  0_f64),
        Quaternion::new(-7_f64, 3_f64, 17_f64, 16_f64),
    );

    assert!(dual_quaternion.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular7() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(2_f64, 9_f64,  -5_f64, -1_f64),
        Quaternion::new(8_f64, 19_f64,  8_f64,  8_f64),
    );

    assert!(dual_quaternion.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_is_invertible_rectangular8() {
    let dual_quaternion = DualQuaternion::from_parts(
        Quaternion::new(8_f64,   4_f64, 4_f64, 15_f64),
        Quaternion::new(15_f64, -9_f64, 3_f64, 10_f64),
    );

    assert!(dual_quaternion.is_invertible());
}
