use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix2x2,
    Unit,
    Vector2,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

#[test]
fn test_from_angle() {
    let matrix: Matrix2x2<f64> = Matrix2x2::from_angle(Radians::full_turn_div_4());
    let unit_x = Vector2::unit_x();
    let unit_y = Vector2::unit_y();
    let expected = unit_y;
    let result = matrix * unit_x;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);

    let expected = -unit_x;
    let result = matrix * unit_y;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_rotation_between() {
    let unit_x: Vector2<f64> = Vector2::unit_x();
    let unit_y: Vector2<f64> = Vector2::unit_y();
    let expected = Matrix2x2::new(
         0_f64, 1_f64,
        -1_f64, 0_f64,
    );
    let result = Matrix2x2::rotation_between(&unit_x, &unit_y);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_rotation_between_axis() {
    let unit_x: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_x());
    let unit_y: Unit<Vector2<f64>> = Unit::from_value(Vector2::unit_y());
    let expected = Matrix2x2::new(
         0_f64, 1_f64,
        -1_f64, 0_f64,
    );
    let result = Matrix2x2::rotation_between_axis(&unit_x, &unit_y);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
