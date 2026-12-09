use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix4x4,
    Normed,
    Point3,
    Unit,
    Vector3,
    Vector4,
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
    let matrix = Matrix4x4::from_affine_angle_x(angle);
    let expected = unit_z.extend(0_f64);
    let result = matrix * unit_y.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle_y() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_z = Vector3::unit_z();
    let unit_x = Vector3::unit_x();
    let matrix = Matrix4x4::from_affine_angle_y(angle);
    let expected = unit_x.extend(0_f64);
    let result = matrix * unit_z.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_angle_z() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_x = Vector3::unit_x();
    let unit_y = Vector3::unit_y();
    let matrix = Matrix4x4::from_affine_angle_z(angle);
    let expected = unit_y.extend(0_f64);
    let result = matrix * unit_x.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_angle_x() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_y = Vector3::unit_y();
    let unit_z = Vector3::unit_z();
    let matrix = Matrix4x4::from_affine_angle_x(angle);
    let expected = unit_z.extend(0_f64);
    let result = matrix * unit_y.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_angle_y() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_z = Vector3::unit_z();
    let unit_x = Vector3::unit_x();
    let matrix = Matrix4x4::from_affine_angle_y(angle);
    let expected = unit_x.extend(0_f64);
    let result = matrix * unit_z.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_angle_z() {
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let unit_x = Vector3::unit_x();
    let unit_y = Vector3::unit_y();
    let matrix = Matrix4x4::from_affine_angle_z(angle);
    let expected = unit_y.extend(0_f64);
    let result = matrix * unit_x.extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_from_affine_axis_angle() {
    let angle: Radians<f64> = Radians::full_turn_div_2();
    let axis = Unit::from_value((1_f64 / f64::sqrt(2_f64)) * Vector3::new(1_f64, 1_f64, 0_f64));
    let vector = Vector4::new(1_f64, 1_f64, -1_f64, 0_f64);
    let matrix = Matrix4x4::from_affine_axis_angle(&axis, angle);
    let expected = Vector4::new(1_f64, 1_f64, 1_f64, 0_f64);
    let result = matrix * vector;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_at_rh_at_origin() {
    let eye = Point3::new(0_f64, 0_f64, 0_f64);
    let target = Point3::new(1_f64, 1_f64, 1_f64);
    let up = Vector3::unit_y();
    let minus_unit_z = -Vector3::unit_z();
    let look_at = Matrix4x4::look_at_rh(&eye, &target, &up);
    let direction = target - Point3::origin();
    let expected = minus_unit_z.extend(0_f64);
    let result = look_at * direction.normalize().extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_at_lh_at_origin() {
    let eye = Point3::new(0_f64, 0_f64, 0_f64);
    let target = Point3::new(1_f64, 1_f64, 1_f64);
    let up = Vector3::unit_y();
    let unit_z = Vector3::unit_z();
    let look_at = Matrix4x4::look_at_lh(&eye, &target, &up);
    let direction = target - Point3::origin();
    let expected = unit_z.extend(0_f64);
    let result = look_at * direction.normalize().extend(0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_at_lh_no_displacement_or_rotation() {
    let eye = Point3::new(0_f64, 0_f64, 0_f64);
    let target = Point3::new(0_f64, 0_f64, 1_f64);
    let up = Vector3::unit_y();
    let look_at = Matrix4x4::look_at_lh(&eye, &target, &up);
    let direction = target - Point3::origin();
    let expected = Vector4::new(0_f64, 0_f64, 1_f64, 0_f64);
    let result = look_at * direction.normalize().extend(0_f64);

    assert_eq!(result, expected);
}

#[test]
fn test_look_at_rh_no_displacement_or_rotation() {
    let eye = Point3::new(0_f64, 0_f64, 0_f64);
    let target = Point3::new(0_f64, 0_f64, 1_f64);
    let up = Vector3::unit_y();
    let look_at = Matrix4x4::look_at_rh(&eye, &target, &up);
    let expected = Vector4::new(0_f64, 0_f64, 0_f64, 1_f64);
    let result = look_at * eye.to_homogeneous();

    assert_eq!(result, expected);
}

#[test]
fn test_look_at_lh_eye_to_origin() {
    let eye = Point3::new(-1_f64, -1_f64, -1_f64);
    let target = Point3::new(1_f64, 1_f64, 1_f64);
    let up = Vector3::unit_y();
    let look_at = Matrix4x4::look_at_lh(&eye, &target, &up);
    let expected = Vector4::unit_w();
    let result = look_at * eye.to_homogeneous();

    assert_eq!(result, expected);
}

#[test]
fn test_look_at_rh_eye_to_origin() {
    let eye = Point3::new(-1_f64, -1_f64, -1_f64);
    let target = Point3::new(1_f64, 1_f64, 1_f64);
    let up = Vector3::unit_y();
    let look_at = Matrix4x4::look_at_rh(&eye, &target, &up);
    let expected = Vector4::unit_w();
    let result = look_at * eye.to_homogeneous();

    assert_eq!(result, expected);
}

#[test]
fn test_look_to_lh1() {
    let eye = Point3::new(1_f64, 1_f64, 1_f64);
    let direction = (eye - Point3::origin()).normalize();
    let up = Vector3::unit_y();
    let unit_z = Vector3::unit_z().to_homogeneous();
    let look_to = Matrix4x4::look_to_lh(&eye, &direction, &up);
    let expected = unit_z;
    let result = look_to * direction.normalize().to_homogeneous();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_look_to_lh2() {
    let eye = Point3::new(1_f64, 1_f64, 1_f64);
    let direction = (eye - Point3::origin()).normalize();
    let up = Vector3::unit_y();
    let minus_unit_z = (-Vector3::unit_z()).to_homogeneous();
    let look_to = Matrix4x4::look_to_lh(&eye, &direction, &up);
    let expected = minus_unit_z;
    let result = look_to * (-direction).normalize().to_homogeneous();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
