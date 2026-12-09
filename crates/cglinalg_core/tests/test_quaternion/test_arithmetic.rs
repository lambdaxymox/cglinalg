use cglinalg_core::{
    Quaternion,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_unit_axis_quaternions() {
    let i = Quaternion::unit_x();
    let j = Quaternion::unit_y();
    let k = Quaternion::unit_z();

    let result_i = 4_f64 * i;
    let expected_i = Quaternion::from_parts(
        0_f64,
        Vector3::new(4_f64, 0_f64, 0_f64),
    );
    let result_j = 4_f64 * j;
    let expected_j = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 4_f64, 0_f64),
    );
    let result_k = 4_f64 * k;
    let expected_k = Quaternion::from_parts(
        0_f64,
        Vector3::new(0_f64, 0_f64, 4_f64),
    );

    assert_eq!(result_i, expected_i);
    assert_eq!(result_j, expected_j);
    assert_eq!(result_k, expected_k);
}

#[test]
fn test_quaternion_addition() {
    let q0 = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);
    let q1 = Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32);
    let expected = Quaternion::new(6_i32, 8_i32, 10_i32, 12_i32);
    let result = q0 + q1;

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_subtraction() {
    let q0 = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);
    let q1 = Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32);
    let expected = Quaternion::new(-4_i32, -4_i32, -4_i32, -4_i32);
    let result = q0 - q1;

    assert_eq!(result, expected);
}

#[test]
fn test_quaternion_unit_squares() {
    let i = Quaternion::<f64>::unit_x();
    let j = Quaternion::<f64>::unit_y();
    let k = Quaternion::<f64>::unit_z();
    let minus_one = -Quaternion::identity();

    assert_eq!(i * i, minus_one);
    assert_eq!(j * j, minus_one);
    assert_eq!(k * k, minus_one);
}

#[test]
fn test_quaternion_product_of_all_unit_axis_quaternions() {
    let i = Quaternion::<f64>::unit_x();
    let j = Quaternion::<f64>::unit_y();
    let k = Quaternion::<f64>::unit_z();
    let minus_one = -Quaternion::identity();

    assert_eq!(i * j * k, minus_one);
}

#[test]
fn test_quaternion_unit_products() {
    let i = Quaternion::<f64>::unit_x();
    let j = Quaternion::<f64>::unit_y();
    let k = Quaternion::<f64>::unit_z();

    assert_eq!(i * j, k);
    assert_eq!(j * i, -k);
    assert_eq!(j * k, i);
    assert_eq!(k * j, -i);
    assert_eq!(k * i, j);
    assert_eq!(i * k, -j);
}
