use cglinalg_core::{
    Vector1,
    Vector2,
};

#[test]
fn test_components1() {
    let vector = Vector1::new(1_i32);

    assert_eq!(vector[0], 1_i32);

    assert_eq!(&vector[0..0], &[]);
    assert_eq!(&vector[1..1], &[]);

    assert_eq!(&vector[0..1], &[1_i32]);

    assert_eq!(&vector[0..], &[1_i32]);
    assert_eq!(&vector[1..], &[]);

    assert_eq!(&vector[..0], &[]);
    assert_eq!(&vector[..1], &[1_i32]);

    assert_eq!(&vector[..], &[1_i32]);
}

#[test]
fn test_components2() {
    let vector = Vector1::new(1_i32);

    assert_eq!(vector.x, vector[0]);
}

#[test]
#[should_panic]
fn test_vector_components_out_of_bounds1() {
    let vector = Vector1::new(1_f32);

    assert_eq!(vector[1], vector[1]);
}

#[test]
#[should_panic]
fn test_vector_components_out_of_bounds2() {
    let vector = Vector1::new(1_f32);

    assert_eq!(vector[usize::MAX], vector[usize::MAX]);
}

#[test]
fn test_addition1() {
    // let c = 802.3435169_f32;
    let vector1 = Vector1::from(-23.43_f32);
    let vector2 = Vector1::from(426.1_f32);
    let expected = Vector1::from(vector1.x + vector2.x);
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction1() {
    // let c = 802.3435169_f32;
    let vector1 = Vector1::from(-23.43_f32);
    let vector2 = Vector1::from(426.1_f32);
    let expected = Vector1::from(vector1.x - vector2.x);
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication1() {
    let c = 802.3435169_f32;
    let vector1 = Vector1::from(-23.43_f32);
    // let vector2 = Vector1::from(426.1_f32);
    let expected = Vector1::from(vector1.x * c);
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division1() {
    let c = 802.3435169_f32;
    let vector1 = Vector1::from(-23.43_f32);
    // let vector2 = Vector1::from(426.1_f32);
    let expected = Vector1::from(vector1.x / c);
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_addition2() {
    // let c = 33.249539_f32;
    let vector1 = Vector1::from(27.6189_f32);
    let vector2 = Vector1::from(258.083_f32);
    let expected = Vector1::from(vector1.x + vector2.x);
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction2() {
    // let c = 33.249539_f32;
    let vector1 = Vector1::from(27.6189_f32);
    let vector2 = Vector1::from(258.083_f32);
    let expected = Vector1::from(vector1.x - vector2.x);
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication2() {
    let c = 33.249539_f32;
    let vector1 = Vector1::from(27.6189_f32);
    // let vector2 = Vector1::from(258.083_f32);
    let expected = Vector1::from(vector1.x * c);
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division2() {
    let c = 33.249539_f32;
    let vector1 = Vector1::from(27.6189_f32);
    // let vector2 = Vector1::from(258.083_f32);
    let expected = Vector1::from(vector1.x / c);
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_addition3() {
    // let c = 7.04217_f32;
    let vector1 = Vector1::from(0_f32);
    let vector2 = Vector1::from(0_f32);
    let expected = Vector1::from(vector1.x + vector2.x);
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction3() {
    // let c = 7.04217_f32;
    let vector1 = Vector1::from(0_f32);
    let vector2 = Vector1::from(0_f32);
    let expected = Vector1::from(vector1.x - vector2.x);
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication3() {
    let c = 7.04217_f32;
    let vector1 = Vector1::from(0_f32);
    // let vector2 = Vector1::from(0_f32);
    let expected = Vector1::from(vector1.x * c);
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division3() {
    let c = 7.04217_f32;
    let vector1 = Vector1::from(0_f32);
    // let vector2 = Vector1::from(0_f32);
    let expected = Vector1::from(vector1.x / c);
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_addition4() {
    // let c = 61.891390_f32;
    let vector1 = Vector1::from(8827.1983_f32);
    let vector2 = Vector1::from(89_f32);
    let expected = Vector1::from(vector1.x + vector2.x);
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction4() {
    // let c = 61.891390_f32;
    let vector1 = Vector1::from(8827.1983_f32);
    let vector2 = Vector1::from(89_f32);
    let expected = Vector1::from(vector1.x - vector2.x);
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication4() {
    let c = 61.891390_f32;
    let vector1 = Vector1::from(8827.1983_f32);
    // let vector2 = Vector1::from(89_f32);
    let expected = Vector1::from(c * vector1.x);
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division4() {
    let c = 61.891390_f32;
    let vector1 = Vector1::from(8827.1983_f32);
    // let vector2 = Vector1::from(89_f32);
    let expected = Vector1::from(vector1.x / c);
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_vector_times_zero_equals_zero() {
    let vector = Vector1::new(1_f32);

    assert_eq!(vector * 0_f32, Vector1::zero());
}

#[test]
fn test_zero_times_vector_equals_zero() {
    let vector = Vector1::new(1_f32);

    assert_eq!(0_f32 * vector, Vector1::zero());
}

#[test]
fn test_as_ref() {
    let vector = Vector1::new(1_i32);
    let vector_ref: &[i32; 1] = vector.as_ref();

    assert_eq!(vector_ref, &[1]);
}

#[test]
fn test_indexes_and_variables() {
    let vector = Vector1::new(1_i32);

    assert_eq!(vector[0], vector.x);
}

#[test]
fn test_as_mut() {
    let mut vector = Vector1::new(1_i32);
    let vector_ref: &mut [i32; 1] = vector.as_mut();
    vector_ref[0] = 5_i32;

    assert_eq!(vector.x, 5);
}

#[test]
fn test_vector_addition_over_integers_commutative() {
    let vector1 = Vector1::new(2_i32);
    let vector2 = Vector1::new(3_i32);

    assert_eq!(vector1 + vector2, vector2 + vector1);
}

#[test]
fn test_negative_zero_equals_positive_zero() {
    let zero: Vector1<f32> = Vector1::zero();

    assert_eq!(zero, -zero);
}

#[test]
fn test_zero_vector_zero_norm() {
    let zero: Vector1<f32> = Vector1::zero();

    assert_eq!(zero.norm(), 0_f32);
}

#[test]
fn test_vector_index_matches_component() {
    let vector = Vector1::new(1_i32);

    assert_eq!(vector.x, vector[0]);
}

#[test]
fn test_norm() {
    let vector = Vector1::new(4_f64);
    let expected = 4_f64;
    let result = vector.norm();

    assert_eq!(result, expected);
}

#[test]
fn test_norm_unit_vectors() {
    let unit_x: Vector1<f64> = Vector1::unit_x();

    assert_eq!(unit_x.norm_squared(), 1_f64);
    assert_eq!(unit_x.norm(), 1_f64);
}

#[test]
fn test_extend() {
    let vector = Vector1::new(1_i32);
    let expected = Vector2::new(1_i32, 2_i32);
    let result = vector.extend(2_i32);

    assert_eq!(result, expected);
}

#[test]
fn test_to_homogeneous() {
    let vector = Vector1::new(1_f64);
    let expected = Vector2::new(1_f64, 0_f64);
    let result = vector.to_homogeneous();

    assert_eq!(result, expected);
}
