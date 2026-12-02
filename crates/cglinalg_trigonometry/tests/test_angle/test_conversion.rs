use cglinalg_trigonometry::{
    Degrees,
    Radians,
};

use core::f64;

#[rustfmt::skip]
#[test]
fn convert_radians_to_degrees() {
    let pi = f64::consts::PI;

    assert_eq!(Degrees::from(Radians(0_f64)),              Degrees(0_f64));
    assert_eq!(Degrees::from(Radians(pi / 4_f64)),         Degrees(45_f64));
    assert_eq!(Degrees::from(Radians(pi / 2_f64)),         Degrees(90_f64));
    assert_eq!(Degrees::from(Radians(3_f64 * pi / 4_f64)), Degrees(135_f64));
    assert_eq!(Degrees::from(Radians(pi)),                 Degrees(180_f64));
    assert_eq!(Degrees::from(Radians(5_f64 * pi / 4_f64)), Degrees(225_f64));
    assert_eq!(Degrees::from(Radians(3_f64 * pi / 2_f64)), Degrees(270_f64));
    assert_eq!(Degrees::from(Radians(7_f64 * pi / 4_f64)), Degrees(315_f64));
    assert_eq!(Degrees::from(Radians(2_f64 * pi)),         Degrees(360_f64));
}

#[rustfmt::skip]
#[test]
fn convert_degrees_to_radians() {
    let pi = f64::consts::PI;

    assert_eq!(Radians::from(Degrees(0_f64)),   Radians(0_f64));
    assert_eq!(Radians::from(Degrees(45_f64)),  Radians(pi / 4_f64));
    assert_eq!(Radians::from(Degrees(90_f64)),  Radians(pi / 2_f64));
    assert_eq!(Radians::from(Degrees(135_f64)), Radians(3_f64 * pi / 4_f64));
    assert_eq!(Radians::from(Degrees(180_f64)), Radians(pi));
    assert_eq!(Radians::from(Degrees(225_f64)), Radians(5_f64 * pi / 4_f64));
    assert_eq!(Radians::from(Degrees(270_f64)), Radians(3_f64 * pi / 2_f64));
    assert_eq!(Radians::from(Degrees(315_f64)), Radians(7_f64 * pi / 4_f64));
    assert_eq!(Radians::from(Degrees(360_f64)), Radians(2_f64 * pi));
}
