use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix3x3,
    Normed,
    Point3,
    Unit,
    Vector2,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

#[test]
fn test_from_angle_x() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_y = Vector3::unit_y();
    let unit_z = Vector3::unit_z();
    let matrix = Matrix3x3::from_angle_x(angle);
    let expected = unit_z;
    let result = matrix * unit_y;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle_y() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_z = Vector3::unit_z();
    let unit_x = Vector3::unit_x();
    let matrix = Matrix3x3::from_angle_y(angle);
    let expected = unit_x;
    let result = matrix * unit_z;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle_z() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_x = Vector3::unit_x();
    let unit_y = Vector3::unit_y();
    let matrix = Matrix3x3::from_angle_z(angle);
    let expected = unit_y;
    let result = matrix * unit_x;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_axis_angle() {
    let angle: Radians<f64> = Radians::full_turn_div_2();
    let axis = Unit::from_value((1_f64 / f64::sqrt(2_f64)) * Vector3::new(1_f64, 1_f64, 0_f64));
    let vector = Vector3::new(1_f64, 1_f64, -1_f64);
    let matrix = Matrix3x3::from_axis_angle(&axis, angle);
    let expected = Vector3::new(1_f64, 1_f64, 1_f64);
    let result = matrix * vector;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_angle() {
    let matrix: Matrix3x3<f64> = Matrix3x3::from_affine_angle(Radians::full_turn_div_4());
    let unit_x = Vector2::unit_x();
    let unit_y = Vector2::unit_y();
    let expected = unit_y.extend(0_f64);
    let result = matrix * unit_x.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected = -unit_x.extend(0_f64);
    let result = matrix * unit_y.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_to_lh() {
    let direction = Vector3::new(1_f64, 1_f64, 1_f64);
    let up = Vector3::unit_y();
    let unit_z = Vector3::unit_z();
    let look_to = Matrix3x3::look_to_lh(&direction, &up);
    let expected = unit_z;
    let result = look_to * direction.normalize();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_to_rh() {
    let direction = Vector3::new(1_f64, 1_f64, 1_f64).normalize();
    let up = Vector3::unit_y();
    let minus_unit_z = -Vector3::unit_z();
    let look_to = Matrix3x3::look_to_rh(&direction, &up);
    let expected = minus_unit_z;
    let result = look_to * direction;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_at_lh() {
    let eye = Point3::new(-1_f64, -1_f64, -1_f64);
    let target = Point3::origin();
    let direction = target - eye;
    let up = Vector3::unit_y();
    let unit_z = Vector3::unit_z();
    let look_at = Matrix3x3::look_at_lh(&eye, &target, &up);
    let expected = unit_z;
    let result = look_at * direction.normalize();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_at_rh() {
    let eye = Point3::new(-1_f64, -1_f64, -1_f64);
    let target = Point3::origin();
    let direction = target - eye;
    let up = Vector3::unit_y();
    let minus_unit_z = -Vector3::unit_z();
    let look_at = Matrix3x3::look_at_rh(&eye, &target, &up);
    let expected = minus_unit_z;
    let result = look_at * direction.normalize();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_rotation_between() {
    let unit_x: Vector3<f64> = Vector3::unit_x();
    let unit_y: Vector3<f64> = Vector3::unit_y();
    let expected = Matrix3x3::new(
         0_f64, 1_f64, 0_f64,
        -1_f64, 0_f64, 0_f64,
         0_f64, 0_f64, 1_f64,
    );
    let result = Matrix3x3::rotation_between(&unit_x, &unit_y).unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
