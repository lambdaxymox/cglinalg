use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

#[rustfmt::skip]
fn axes() -> [Unit<Vector3<f64>>; 6] {
    [
        Unit::from_value( Vector3::unit_x()),
        Unit::from_value(-Vector3::unit_x()),
        Unit::from_value( Vector3::unit_y()),
        Unit::from_value(-Vector3::unit_y()),
        Unit::from_value( Vector3::unit_z()),
        Unit::from_value(-Vector3::unit_z()),
    ]
}

#[test]
fn test_square_root_principal_branch_boundary() {
    let axes = axes();
    let angle = Radians(2_f64 * f64::consts::PI);
    for axis in axes.iter() {
        let quaternion = Quaternion::from_axis_angle(axis, angle);
        let expected = Quaternion::unit_x();
        let result = quaternion.sqrt();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_square_root_principal_branch_boundary_before() {
    let axes = axes();
    let base_angle = 2_f64 * f64::consts::PI;
    let delta_angle = 1e-4;
    for axis in axes.iter() {
        for multiplier in 1..100 {
            let epsilon = (multiplier as f64) * delta_angle;
            let quaternion = {
                let angle = Radians(base_angle - epsilon);
                Quaternion::from_axis_angle(axis, angle)
            };
            let expected = {
                let theta = f64::consts::PI - epsilon / 2_f64;
                let cos_theta_over_two = f64::cos(theta / 2_f64);
                let sin_theta_over_two = f64::sin(theta / 2_f64);
                Quaternion::from_parts(cos_theta_over_two, sin_theta_over_two * axis.into_inner())
            };
            let result = quaternion.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= 1e-8);
        }
    }
}

#[test]
fn test_square_root_principal_branch_boundary_after() {
    let axes = axes();
    let base_angle = 2_f64 * f64::consts::PI;
    let delta_angle = 1e-4;
    for axis in axes.iter() {
        for multiplier in 1..100 {
            let epsilon = (multiplier as f64) * delta_angle;
            let quaternion = {
                let angle = Radians(base_angle + epsilon);
                Quaternion::from_axis_angle(axis, angle)
            };
            let expected = {
                let theta = -(f64::consts::PI - epsilon / 2_f64);
                let cos_theta_over_two = f64::cos(theta / 2_f64);
                let sin_theta_over_two = f64::sin(theta / 2_f64);
                Quaternion::from_parts(cos_theta_over_two, sin_theta_over_two * axis.into_inner())
            };
            let result = quaternion.sqrt();

            assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= 1e-8);
        }
    }
}
