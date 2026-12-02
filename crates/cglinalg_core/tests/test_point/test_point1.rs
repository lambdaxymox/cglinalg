use cglinalg_core::{
    Point1,
    Point2,
    Vector1,
    Vector2,
};

#[test]
fn test_components1() {
    let point = Point1::new(1_i32);

    assert_eq!(point[0], 1_i32);

    assert_eq!(&point[0..0], &[]);
    assert_eq!(&point[1..1], &[]);

    assert_eq!(&point[0..1], &[1_i32]);

    assert_eq!(&point[0..], &[1_i32]);
    assert_eq!(&point[1..], &[]);

    assert_eq!(&point[..0], &[]);
    assert_eq!(&point[..1], &[1_i32]);

    assert_eq!(&point[..], &[1_i32]);
}

#[test]
fn test_components2() {
    let point = Point1::new(1_i32);

    assert_eq!(point.x, point[0]);
}

#[test]
#[should_panic]
fn test_point_components_out_of_bounds1() {
    let point = Point1::new(1_i32);

    assert_eq!(point[1], point[1]);
}

#[test]
#[should_panic]
fn test_point_components_out_of_bounds2() {
    let point = Point1::new(1_i32);

    assert_eq!(point[usize::MAX], point[usize::MAX]);
}

#[test]
fn test_addition() {
    let p = Point1::new(27.6189_f64);
    let v = Vector1::new(258.083_f64);
    let expected = Point1::new(p.x + v.x);
    let result = p + v;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction_point_vector() {
    let p = Point1::new(-23.43_f64);
    let v = Vector1::new(426.1_f64);
    let expected = Point1::new(p.x - v.x);
    let result = p - v;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction_point_point() {
    let p1 = Point1::new(-23.43_f64);
    let p2 = Point1::new(426.1_f64);
    let expected = Vector1::new(p1.x - p2.x);
    let result = p1 - p2;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_multiplication() {
    let c = 33.249539_f64;
    let p = Point1::from(27.6189_f64);
    let expected = Point1::from(p.x * c);
    let result = p * c;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_division() {
    let c = 33.249539_f64;
    let p = Point1::from(27.6189_f64);
    let expected = Point1::from(p.x / c);
    let result = p / c;

    assert_eq!(result, expected);
}

#[test]
fn test_point_times_zero_equals_zero() {
    let p = Point1::new(1_f32);

    assert_eq!(p * 0_f32, Point1::new(0_f32));
}

#[test]
fn test_zero_times_point_equals_zero() {
    let p = Point1::new(1_f32);

    assert_eq!(0_f32 * p, Point1::new(0_f32));
}

#[test]
fn test_as_ref() {
    let p = Point1::new(1_i32);
    let p_ref: &[i32; 1] = p.as_ref();

    assert_eq!(p_ref, &[1_i32]);
}

#[test]
fn test_indexes_and_variables() {
    let p = Point1::new(1_i32);

    assert_eq!(p[0], p.x);
}

#[test]
fn test_as_mut() {
    let mut p = Point1::new(1_i32);
    let p_ref: &mut [i32; 1] = p.as_mut();
    p_ref[0] = 5_i32;

    assert_eq!(p.x, 5_i32);
}

#[test]
fn test_zero_point_zero_norm() {
    let zero = Point1::new(0_f32);

    assert_eq!(zero.norm(), 0_f32);
}

#[test]
fn test_point_index_matches_component() {
    let p = Point1::new(1_i32);

    assert_eq!(p.x, p[0]);
}

#[test]
fn test_extend() {
    let point = Point1::new(1_i32);
    let expected = Point2::new(1_i32, 2_i32);
    let result = point.extend(2_i32);

    assert_eq!(result, expected);
}

#[test]
fn test_to_homogeneous() {
    let point = Point1::new(1_f64);
    let expected = Vector2::new(1_f64, 1_f64);
    let result = point.to_homogeneous();

    assert_eq!(result, expected);
}

#[test]
fn test_from_homogeneous1() {
    let vector = Vector2::new(4_f64, 2_f64);
    let expected = Some(Point1::new(4_f64 / 2_f64));
    let result = Point1::from_homogeneous(&vector);

    assert_eq!(result, expected);
}

#[test]
fn test_from_homogeneous2() {
    let vector = Vector2::new(4_f64, 0_f64);
    let result = Point1::from_homogeneous(&vector);

    assert!(result.is_none());
}
