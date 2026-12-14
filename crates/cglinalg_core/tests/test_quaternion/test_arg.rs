use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
fn angles1() -> ([Radians<f64>; 25], [Radians<f64>; 25]) {
    let pi = f64::consts::PI;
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
    let half_angles = [
        Radians(0_f64),
        Radians(pi / 32_f64),          Radians(3_f64 * pi / 32_f64),  Radians(5_f64 * pi / 32_f64),
        Radians(7_f64 * pi / 32_f64),  Radians(9_f64 * pi / 32_f64),  Radians(11_f64 * pi / 32_f64),
        Radians(13_f64 * pi / 32_f64), Radians(15_f64 * pi / 32_f64),
        Radians(pi / 24_f64),          Radians(5_f64 * pi / 24_f64),  Radians(7_f64 * pi / 24_f64),
        Radians(11_f64 * pi / 24_f64),
        Radians(pi / 16_f64),          Radians(3_f64 * pi / 16_f64),  Radians(5_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 16_f64),
        Radians(pi / 12_f64),          Radians(5_f64 * pi / 12_f64),
        Radians(pi / 8_f64),           Radians(3_f64 * pi / 8_f64),
        Radians(pi / 6_f64),           Radians(2_f64 * pi / 6_f64),
        Radians(pi / 4_f64),
        Radians(pi / 2_f64),
    ];

    (angles, half_angles)
}

#[rustfmt::skip]
fn angles2() -> ([Radians<f64>; 25], [Radians<f64>; 25]) {
    let pi = f64::consts::PI;
    let angles = [
        Radians(0_f64),
        Radians(17_f64 * pi / 16_f64), Radians(19_f64 * pi / 16_f64), Radians(21_f64 * pi / 16_f64),
        Radians(23_f64 * pi / 16_f64), Radians(25_f64 * pi / 16_f64), Radians(27_f64 * pi / 16_f64),
        Radians(29_f64 * pi / 16_f64), Radians(31_f64 * pi / 16_f64),
        Radians(13_f64 * pi / 12_f64), Radians(17_f64 * pi / 12_f64), Radians(19_f64 * pi / 12_f64),
        Radians(23_f64 * pi / 12_f64),
        Radians(9_f64 * pi / 8_f64),   Radians(11_f64 * pi / 8_f64),  Radians(13_f64 * pi / 8_f64),
        Radians(15_f64 * pi / 8_f64),
        Radians(7_f64 * pi / 6_f64),   Radians(11_f64 * pi / 6_f64),
        Radians(5_f64 * pi / 4_f64),   Radians(7_f64 * pi / 4_f64),
        Radians(4_f64 * pi / 3_f64),   Radians(5_f64 * pi / 3_f64),
        Radians(3_f64 * pi / 2_f64),
        Radians(2_f64 * pi),
    ];
    let half_angles = [
        Radians(0_f64),
        Radians(17_f64 * pi / 32_f64), Radians(19_f64 * pi / 32_f64), Radians(21_f64 * pi / 32_f64),
        Radians(23_f64 * pi / 32_f64), Radians(25_f64 * pi / 32_f64), Radians(27_f64 * pi / 32_f64),
        Radians(29_f64 * pi / 32_f64), Radians(31_f64 * pi / 32_f64),
        Radians(13_f64 * pi / 24_f64), Radians(17_f64 * pi / 24_f64), Radians(19_f64 * pi / 24_f64),
        Radians(23_f64 * pi / 24_f64),
        Radians(9_f64 * pi / 16_f64),  Radians(11_f64 * pi / 16_f64), Radians(13_f64 * pi / 16_f64),
        Radians(15_f64 * pi / 16_f64),
        Radians(7_f64 * pi / 12_f64),  Radians(11_f64 * pi / 12_f64),
        Radians(5_f64 * pi / 8_f64),   Radians(7_f64 * pi / 8_f64),
        Radians(4_f64 * pi / 6_f64),   Radians(5_f64 * pi / 6_f64),
        Radians(3_f64 * pi / 4_f64),
        Radians(2_f64 * pi / 2_f64),
    ];

    (angles, half_angles)
}

#[rustfmt::skip]
fn axes1() -> [Unit<Vector3<f64>>; 6] {
    [
        Unit::from_value( Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value( Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value( Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ]
}

#[rustfmt::skip]
fn axes2() -> [Unit<Vector3<f64>>; 12] {
    [
        Unit::from_value(Vector3::new( 1_f64,  1_f64, 0_f64)),
        Unit::from_value(Vector3::new( 1_f64, -1_f64, 0_f64)),
        Unit::from_value(Vector3::new(-1_f64,  1_f64, 0_f64)),
        Unit::from_value(Vector3::new(-1_f64, -1_f64, 0_f64)),

        Unit::from_value(Vector3::new( 1_f64, 0_f64,  1_f64)),
        Unit::from_value(Vector3::new( 1_f64, 0_f64, -1_f64)),
        Unit::from_value(Vector3::new(-1_f64, 0_f64,  1_f64)),
        Unit::from_value(Vector3::new(-1_f64, 0_f64, -1_f64)),

        Unit::from_value(Vector3::new(0_f64,  1_f64,  1_f64)),
        Unit::from_value(Vector3::new(0_f64,  1_f64, -1_f64)),
        Unit::from_value(Vector3::new(0_f64, -1_f64,  1_f64)),
        Unit::from_value(Vector3::new(0_f64, -1_f64, -1_f64)),
    ]
}

#[rustfmt::skip]
fn axes3() -> [Unit<Vector3<f64>>; 8] {
    [
        Unit::from_value(Vector3::new( 1_f64,  1_f64,  1_f64)),
        Unit::from_value(Vector3::new( 1_f64,  1_f64, -1_f64)),
        Unit::from_value(Vector3::new( 1_f64, -1_f64,  1_f64)),
        Unit::from_value(Vector3::new( 1_f64, -1_f64, -1_f64)),
        Unit::from_value(Vector3::new(-1_f64,  1_f64,  1_f64)),
        Unit::from_value(Vector3::new(-1_f64,  1_f64, -1_f64)),
        Unit::from_value(Vector3::new(-1_f64, -1_f64,  1_f64)),
        Unit::from_value(Vector3::new(-1_f64, -1_f64, -1_f64)),
    ]
}

fn scales1() -> [f64; 63] {
    let multipliers = [1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32, 9_i32];
    let powers_of_ten = [1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32];
    let mut scales = [0_f64; 63];
    for i in 0..powers_of_ten.len() {
        for j in 0..multipliers.len() {
            let scale = (multipliers[j] as f64) * f64::powi(10_f64, powers_of_ten[i]);
            scales[j * powers_of_ten.len() + i] = scale;
        }
    }

    scales
}

fn scales2() -> [f64; 36] {
    let multipliers = [1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32, 9_i32];
    let powers_of_ten = [1_i32, 2_i32, 3_i32, 4_i32];
    let mut scales = [0_f64; 36];
    for i in 0..powers_of_ten.len() {
        for j in 0..multipliers.len() {
            let scale = 1_f64 / (multipliers[j] as f64) * f64::powi(10_f64, powers_of_ten[i]);
            scales[j * powers_of_ten.len() + i] = scale;
        }
    }

    scales
}

#[test]
fn test_quaternion_arg_unit_vectors1_1() {
    let (angles, half_angles) = angles1();
    let axes = axes1();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = half_angles[i].0;
            let result = quaternion.arg();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_arg_unit_vectors1_2() {
    let (angles, half_angles) = angles1();
    let axes = axes2();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = half_angles[i].0;
            let result = quaternion.arg();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_arg_unit_vectors1_3() {
    let (angles, half_angles) = angles1();
    let axes = axes3();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = half_angles[i].0;
            let result = quaternion.arg();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_arg_unit_vectors2_1() {
    let (angles, half_angles) = angles2();
    let axes = axes1();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = half_angles[i].0;
            let result = quaternion.arg();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_arg_unit_vectors2_2() {
    let (angles, half_angles) = angles2();
    let axes = axes2();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = half_angles[i].0;
            let result = quaternion.arg();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_arg_unit_vectors2_3() {
    let (angles, half_angles) = angles2();
    let axes = axes3();
    for axis in axes.iter() {
        for i in 0..angles.len() {
            let quaternion = Quaternion::from_axis_angle(axis, angles[i]);
            let expected = half_angles[i].0;
            let result = quaternion.arg();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_quaternion_arg_vectors1_1_1() {
    let scales = scales1();
    let (angles, half_angles) = angles1();
    let axes = axes1();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors1_1_2() {
    let scales = scales1();
    let (angles, half_angles) = angles1();
    let axes = axes2();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors1_1_3() {
    let scales = scales1();
    let (angles, half_angles) = angles1();
    let axes = axes3();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors1_2_1() {
    let scales = scales1();
    let (angles, half_angles) = angles2();
    let axes = axes1();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors1_2_2() {
    let scales = scales1();
    let (angles, half_angles) = angles2();
    let axes = axes2();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors1_2_3() {
    let scales = scales1();
    let (angles, half_angles) = angles2();
    let axes = axes3();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors2_1_1() {
    let scales = scales2();
    let (angles, half_angles) = angles1();
    let axes = axes1();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors2_1_2() {
    let scales = scales2();
    let (angles, half_angles) = angles1();
    let axes = axes2();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors2_1_3() {
    let scales = scales2();
    let (angles, half_angles) = angles1();
    let axes = axes3();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors2_2_1() {
    let scales = scales2();
    let (angles, half_angles) = angles2();
    let axes = axes1();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors2_2_2() {
    let scales = scales2();
    let (angles, half_angles) = angles2();
    let axes = axes2();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[test]
fn test_quaternion_arg_vectors2_2_3() {
    let scales = scales2();
    let (angles, half_angles) = angles2();
    let axes = axes3();
    for scale in scales.iter().copied() {
        for axis in axes.iter() {
            for i in 0..angles.len() {
                let quaternion = Quaternion::from_polar_decomposition(scale, angles[i], axis);
                let expected = half_angles[i].0;
                let result = quaternion.arg();

                assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
            }
        }
    }
}

#[rustfmt::skip]
#[test]
fn test_quaternion_arg_rectangular() {
    fn f64_acot(this: f64) -> f64 {
        f64::consts::FRAC_PI_2 - f64::atan(this)
    }

    let quaternions = [
        Quaternion::new( 1_f64, 1_f64,  1_f64,  1_f64),
        Quaternion::new( 1_f64, 2_f64, -1_f64,  0_f64),
        Quaternion::new( 2_f64, 1_f64,  1_f64,  1_f64),
        Quaternion::new( 3_f64, 2_f64,  0_f64,  5_f64),
        Quaternion::new(-2_f64, 1_f64,  4_f64, -1_f64),
        Quaternion::new( 5_f64, 3_f64,  1_f64,  1_f64),
        Quaternion::new( 1_f64, 2_f64,  3_f64,  4_f64),
        Quaternion::new( 2_f64, 2_f64,  2_f64,  2_f64),
        Quaternion::new( 3_f64, 3_f64, -3_f64,  3_f64),
        Quaternion::new( 4_f64, 3_f64,  2_f64,  1_f64),
    ];
    let expected_args = [
        f64::consts::FRAC_PI_3,
        f64::atan(f64::sqrt(5_f64)),
        f64_acot(2_f64 / f64::sqrt(3_f64)),
        f64_acot(3_f64 / f64::sqrt(29_f64)),
        f64::consts::PI - f64::atan(3_f64 / f64::sqrt(2_f64)),
        f64_acot(5_f64 / f64::sqrt(11_f64)),
        f64::atan(f64::sqrt(29_f64)),
        f64::consts::FRAC_PI_3,
        f64::consts::FRAC_PI_3,
        f64_acot(2_f64 * f64::sqrt(2_f64 / 7_f64)),
    ];

    for i in 0..quaternions.len() {
        let expected = expected_args[i];
        let result = quaternions[i].arg();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_scales1() {
    let scales = scales1();
    for scale in scales.iter().copied() {
        assert!(scale > 0_f64);
    }
}

#[test]
fn test_scales2() {
    let scales = scales2();
    for scale in scales.iter().copied() {
        assert!(scale > 0_f64);
    }
}
