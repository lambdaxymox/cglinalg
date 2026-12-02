use cglinalg_core::{
    Vector1,
    Vector2,
    Vector3,
};

#[test]
fn test_components1() {
    let vector = Vector2::new(1_i32, 2_i32);

    assert_eq!(vector[0], 1_i32);
    assert_eq!(vector[1], 2_i32);

    assert_eq!(&vector[0..0], &[]);
    assert_eq!(&vector[1..1], &[]);
    assert_eq!(&vector[2..2], &[]);

    assert_eq!(&vector[0..1], &[1_i32]);
    assert_eq!(&vector[1..2], &[2_i32]);

    assert_eq!(&vector[0..2], &[1_i32, 2_i32]);

    assert_eq!(&vector[0..], &[1_i32, 2_i32]);
    assert_eq!(&vector[1..], &[2_i32]);
    assert_eq!(&vector[2..], &[]);

    assert_eq!(&vector[..0], &[]);
    assert_eq!(&vector[..1], &[1_i32]);
    assert_eq!(&vector[..2], &[1_i32, 2_i32]);

    assert_eq!(&vector[..], &[1_i32, 2_i32]);
}

#[test]
fn test_components2() {
    let vector = Vector2::new(1_i32, 2_i32);

    assert_eq!(vector.x, vector[0]);
    assert_eq!(vector.y, vector[1]);
}

#[test]
#[should_panic]
fn test_vector_components_out_of_bounds1() {
    let vector = Vector2::new(1_f32, 2_f32);

    assert_eq!(vector[2], vector[2]);
}

#[test]
#[should_panic]
fn test_vector_components_out_of_bounds2() {
    let vector = Vector2::new(1_f32, 2_f32);

    assert_eq!(vector[usize::MAX], vector[usize::MAX]);
}

#[test]
fn test_addition1() {
    // let c = 802.3435169_f32;
    let vector1 = Vector2::from((80_f32, 43.569_f32));
    let vector2 = Vector2::from((6.741_f32, 23.5724_f32));
    let expected = Vector2::from((vector1.x + vector2.x, vector1.y + vector2.y));
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction1() {
    // let c = 802.3435169_f32;
    let vector1 = Vector2::from((80_f32, 43.569_f32));
    let vector2 = Vector2::from((6.741_f32, 23.5724_f32));
    let expected = Vector2::from((vector1.x - vector2.x, vector1.y - vector2.y));
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication1() {
    let c = 802.3435169_f32;
    let vector1 = Vector2::from((80_f32, 43.569_f32));
    // let vector2 = Vector2::from((6.741_f32, 23.5724_f32));
    let expected = Vector2::from((c * vector1.x, c * vector1.y));
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division1() {
    let c = 802.3435169_f32;
    let vector1 = Vector2::from((80_f32, 43.569_f32));
    // let vector2 = Vector2::from((6.741_f32, 23.5724_f32));
    let expected = Vector2::from((vector1.x / c, vector1.y / c));
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_addition2() {
    // let c = 33.249539_f32;
    let vector1 = Vector2::from((27.6189_f32, 4.2219_f32));
    let vector2 = Vector2::from((258.083_f32, 42.17_f32));
    let expected = Vector2::from((vector1.x + vector2.x, vector1.y + vector2.y));
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction2() {
    // let c = 33.249539_f32;
    let vector1 = Vector2::from((27.6189_f32, 4.2219_f32));
    let vector2 = Vector2::from((258.083_f32, 42.17_f32));
    let expected = Vector2::from((vector1.x - vector2.x, vector1.y - vector2.y));
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication2() {
    let c = 33.249539_f32;
    let vector1 = Vector2::from((27.6189_f32, 4.2219_f32));
    // let vector2 = Vector2::from((258.083_f32, 42.17_f32));
    let expected = Vector2::from((c * vector1.x, c * vector1.y));
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division2() {
    let c = 33.249539_f32;
    let vector1 = Vector2::from((27.6189_f32, 4.2219_f32));
    // let vector2 = Vector2::from((258.083_f32, 42.17_f32));
    let expected = Vector2::from((vector1.x / c, vector1.y / c));
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_addition3() {
    // let c = 7.04217_f32;
    let vector1 = Vector2::from((70_f32, 49_f32));
    let vector2 = Vector2::from((89.9138_f32, 427.46894_f32));
    let expected = Vector2::from((vector1.x + vector2.x, vector1.y + vector2.y));
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction3() {
    // let c = 7.04217_f32;
    let vector1 = Vector2::from((70_f32, 49_f32));
    let vector2 = Vector2::from((89.9138_f32, 427.46894_f32));
    let expected = Vector2::from((vector1.x - vector2.x, vector1.y - vector2.y));
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication3() {
    let c = 7.04217_f32;
    let vector1 = Vector2::from((70_f32, 49_f32));
    // let vector2 = Vector2::from((89.9138_f32, 427.46894_f32));
    let expected = Vector2::from((c * vector1.x, c * vector1.y));
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division3() {
    let c = 7.04217_f32;
    let vector1 = Vector2::from((70_f32, 49_f32));
    // let vector2 = Vector2::from((89.9138_f32, 427.46894_f32));
    let expected = Vector2::from((vector1.x / c, vector1.y / c));
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_addition4() {
    // let c = 61.891390_f32;
    let vector1 = Vector2::from((8827.1983_f32, 56.31_f32));
    let vector2 = Vector2::from((89_f32, 936.5_f32));
    let expected = Vector2::from((vector1.x + vector2.x, vector1.y + vector2.y));
    let result = vector1 + vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction4() {
    // let c = 61.891390_f32;
    let vector1 = Vector2::from((8827.1983_f32, 56.31_f32));
    let vector2 = Vector2::from((89_f32, 936.5_f32));
    let expected = Vector2::from((vector1.x - vector2.x, vector1.y - vector2.y));
    let result = vector1 - vector2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication4() {
    let c = 61.891390_f32;
    let vector1 = Vector2::from((8827.1983_f32, 56.31_f32));
    // let vector2 = Vector2::from((89_f32, 936.5_f32));
    let expected = Vector2::from((c * vector1.x, c * vector1.y));
    let result = vector1 * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division4() {
    let c = 61.891390_f32;
    let vector1 = Vector2::from((8827.1983_f32, 56.31_f32));
    // let vector2 = Vector2::from((89_f32, 936.5_f32));
    let expected = Vector2::from((vector1.x / c, vector1.y / c));
    let result = vector1 / c;

    assert_eq!(result, expected);
}

#[test]
fn test_vector_times_zero_equals_zero() {
    let vector = Vector2::new(1_f32, 2_f32);

    assert_eq!(vector * 0_f32, Vector2::zero());
}

#[test]
fn test_zero_times_vector_equals_zero() {
    let vector = Vector2::new(1_f32, 2_f32);

    assert_eq!(0_f32 * vector, Vector2::zero());
}

#[test]
fn test_as_ref() {
    let vector = Vector2::new(1_i32, 2_i32);
    let vector_ref: &[i32; 2] = vector.as_ref();

    assert_eq!(vector_ref, &[1, 2]);
}

#[test]
fn test_indexes_and_variables() {
    let vector = Vector2::new(1_i32, 2_i32);

    assert_eq!(vector[0], vector.x);
    assert_eq!(vector[1], vector.y);
}

#[test]
fn test_as_mut() {
    let mut vector = Vector2::new(1_i32, 2_i32);
    let vector_ref: &mut [i32; 2] = vector.as_mut();
    vector_ref[0] = 5;

    assert_eq!(vector.x, 5);
}

#[test]
fn test_vector_addition_over_integers_commutative() {
    let vector1 = Vector2::new(2_i32, 3_i32);
    let vector2 = Vector2::new(4_i32, 5_i32);

    assert_eq!(vector1 + vector2, vector2 + vector1);
}

#[test]
fn test_negative_zero_equals_positive_zero() {
    let zero: Vector2<f32> = Vector2::zero();

    assert_eq!(zero, -zero);
}

#[test]
fn test_zero_vector_zero_norm() {
    let zero: Vector2<f32> = Vector2::zero();

    assert_eq!(zero.norm(), 0_f32);
}

#[test]
fn test_vector_index_matches_component() {
    let vector = Vector2::new(1_i32, 2_i32);

    assert_eq!(vector.x, vector[0]);
    assert_eq!(vector.y, vector[1]);
}

#[test]
fn test_norm1() {
    let vector = Vector2::new(4_f64, 0_f64);
    let expected = 4_f64;
    let result = vector.norm();

    assert_eq!(result, expected);
}

#[test]
fn test_norm2() {
    let vector = Vector2::new(0_f64, 4_f64);
    let expected = 4_f64;
    let result = vector.norm();

    assert_eq!(result, expected);
}

#[test]
fn test_norm_unit_vectors() {
    let unit_x: Vector2<f64> = Vector2::unit_x();
    let unit_y: Vector2<f64> = Vector2::unit_y();

    assert_eq!(unit_x.norm_squared(), 1_f64);
    assert_eq!(unit_x.norm(), 1_f64);
    assert_eq!(unit_y.norm_squared(), 1_f64);
    assert_eq!(unit_y.norm(), 1_f64);
}

#[test]
fn test_extend() {
    let vector = Vector2::new(1_i32, 2_i32);
    let expected = Vector3::new(1_i32, 2_i32, 3_i32);
    let result = vector.extend(3_i32);

    assert_eq!(result, expected);
}

#[test]
fn test_contract() {
    let vector = Vector2::new(1_i32, 2_i32);
    let expected = Vector1::new(1_i32);
    let result = vector.contract();

    assert_eq!(result, expected);
}

#[test]
fn test_to_homogeneous() {
    let vector = Vector2::new(1_f64, 2_f64);
    let expected = Vector3::new(1_f64, 2_f64, 0_f64);
    let result = vector.to_homogeneous();

    assert_eq!(result, expected);
}

#[test]
fn test_from_homogeneous1() {
    let vector = Vector2::new(1_f64, 0_f64);
    let expected = Some(Vector1::new(1_f64));
    let result = vector.from_homogeneous();

    assert_eq!(result, expected);
}

#[test]
fn test_from_homogeneous2() {
    let vector = Vector2::new(1_f64, 2_f64);
    let result = vector.from_homogeneous();

    assert!(result.is_none());
}
