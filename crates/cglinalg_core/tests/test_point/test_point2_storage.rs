use cglinalg_core::Point2;

#[test]
fn test_components1() {
    let point = Point2::new(1_i32, 2_i32);

    assert_eq!(point[0], 1_i32);
    assert_eq!(point[1], 2_i32);
}

#[test]
fn test_components2() {
    let point = Point2::new(1_i32, 2_i32);

    assert_eq!(point.x, point[0]);
    assert_eq!(point.y, point[1]);
}

#[test]
#[should_panic]
fn test_point_components_out_of_bounds1() {
    let point = Point2::new(1_i32, 2_i32);

    assert_eq!(point[2], point[2]);
}

#[test]
#[should_panic]
fn test_point_components_out_of_bounds2() {
    let point = Point2::new(1_i32, 2_i32);

    assert_eq!(point[usize::MAX], point[usize::MAX]);
}

#[test]
fn test_all_slices() {
    let point = Point2::new(1_i32, 2_i32);

    assert_eq!(&point[0..0], &[]);
    assert_eq!(&point[1..1], &[]);
    assert_eq!(&point[2..2], &[]);

    assert_eq!(&point[0..1], &[1_i32]);
    assert_eq!(&point[1..2], &[2_i32]);

    assert_eq!(&point[0..2], &[1_i32, 2_i32]);

    assert_eq!(&point[0..], &[1_i32, 2_i32]);
    assert_eq!(&point[1..], &[2_i32]);
    assert_eq!(&point[2..], &[]);

    assert_eq!(&point[..0], &[]);
    assert_eq!(&point[..1], &[1_i32]);
    assert_eq!(&point[..2], &[1_i32, 2_i32]);

    assert_eq!(&point[..], &[1_i32, 2_i32]);
}
