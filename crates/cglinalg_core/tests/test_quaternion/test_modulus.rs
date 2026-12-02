use cglinalg_core::{
    Normed,
    Quaternion,
    Vector3,
};

#[test]
fn test_unit_axis_quaternions_should_have_unit_norms() {
    let i = Quaternion::<f64>::unit_x();
    let j = Quaternion::<f64>::unit_y();
    let k = Quaternion::<f64>::unit_z();

    assert_eq!(i.norm(), 1_f64);
    assert_eq!(j.norm(), 1_f64);
    assert_eq!(k.norm(), 1_f64);
}

#[test]
fn test_quaternion_modulus() {
    let q = Quaternion::from_parts(3_f64, Vector3::new(34.8_f64, 75.1939_f64, 1.0366_f64));
    let result = q.modulus_squared();
    let expected = 6875.23713677_f64;

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_normalized() {
    let q = Quaternion::from_parts(3_f64, Vector3::new(34.8_f64, 75.1939_f64, 1.0366_f64));
    let result = q.normalize().modulus();
    let expected = 1_f64;

    assert_eq!(result, expected);
}
