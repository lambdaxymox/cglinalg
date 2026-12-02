use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

#[test]
fn test_rotation_between_unit_vectors() {
    let unit_x: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_x());
    let unit_y: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    let unit_z: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    let expected = Quaternion::from_axis_angle(&unit_z, Radians::full_turn_div_4());
    let result = Quaternion::rotation_between_axis(&unit_x, &unit_y).unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_rotation_between_same_unit_vectors() {
    let unit_v1: Unit<Vector3<f64>> = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64));
    let unit_v2: Unit<Vector3<f64>> = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64));
    let unit_z: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    let expected = Quaternion::from_axis_angle(&unit_z, Radians(0_f64));
    let result = Quaternion::rotation_between_axis(&unit_v1, &unit_v2).unwrap();

    assert_eq!(result, expected);
}

#[test]
fn test_rotation_between_vectors() {
    let unit_x: Vector3<f64> = Vector3::unit_x();
    let unit_y: Vector3<f64> = Vector3::unit_y();
    let unit_z: Vector3<f64> = Vector3::unit_z();
    let expected = Quaternion::from_axis_angle(&Unit::from_value(unit_z), Radians::full_turn_div_4());
    let result = Quaternion::rotation_between(&unit_x, &unit_y).unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_rotation_between_same_vectors() {
    let v1 = Vector3::new(1_f64, 1_f64, 0_f64) * 3_f64;
    let v2 = Vector3::new(1_f64, 1_f64, 0_f64) * 3_f64;
    let unit_z = Vector3::unit_z();
    let expected = Quaternion::from_axis_angle(&Unit::from_value(unit_z), Radians(0_f64));
    let result = Quaternion::rotation_between(&v1, &v2).unwrap();

    assert_eq!(result, expected);
}
