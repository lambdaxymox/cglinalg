use approx_cmp::assert_relative_eq;
use cglinalg_core::Quaternion;

use core::f64;

#[test]
fn test_square_root_one() {
    let one: Quaternion<f64> = Quaternion::one();

    assert_eq!(one.sqrt(), one);
}

#[test]
fn test_square_root_minus_one() {
    let minus_one: Quaternion<f64> = Quaternion::new(-1_f64, 0_f64, 0_f64, 0_f64);

    assert_eq!(minus_one.sqrt(), Quaternion::unit_x());
}

#[test]
fn test_square_root_real_quaternion1() {
    for multiplier in 1..10 {
        for power_of_ten in 0..7 {
            let scalar_part = (multiplier as f64) * f64::powi(10_i32 as f64, power_of_ten);
            let scalar = Quaternion::from_real(scalar_part);
            let expected = Quaternion::from_real(f64::sqrt(scalar_part));
            let result = scalar.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_square_root_real_quaternion2() {
    for multiplier in 1..10 {
        for power_of_ten in 0..7 {
            let scalar_part = (multiplier as f64) * f64::powi(10_i32 as f64, -power_of_ten);
            let scalar = Quaternion::from_real(scalar_part);
            let expected = Quaternion::from_real(f64::sqrt(scalar_part));
            let result = scalar.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }
    }
}

#[test]
fn test_square_root_real_quaternion3() {
    for multiplier in 1..10 {
        for power_of_ten in 0..7 {
            let scalar_part = (-multiplier as f64) * f64::powi(10_i32 as f64, power_of_ten);
            let scalar = Quaternion::from_real(scalar_part);
            let sqrt_scalar = scalar.sqrt();

            assert_relative_eq!(
                sqrt_scalar * sqrt_scalar,
                scalar,
                abs_diff_all <= 1e-10,
                relative_all <= <f64>::EPSILON
            );
        }
    }
}

#[test]
fn test_square_root_real_quaternion4() {
    for multiplier in 1..10 {
        for power_of_ten in 0..7 {
            let scalar_part = (-multiplier as f64) * f64::powi(10_i32 as f64, -power_of_ten);
            let scalar = Quaternion::from_real(scalar_part);
            let sqrt_scalar = scalar.sqrt();

            assert_relative_eq!(
                sqrt_scalar * sqrt_scalar,
                scalar,
                abs_diff_all <= 1e-10,
                relative_all <= <f64>::EPSILON
            );
        }
    }
}
