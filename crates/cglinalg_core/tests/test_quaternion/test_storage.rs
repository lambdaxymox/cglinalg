use cglinalg_core::Quaternion;

#[test]
fn test_components() {
    let q = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(q[0], 1_i32);
    assert_eq!(q[1], 2_i32);
    assert_eq!(q[2], 3_i32);
    assert_eq!(q[3], 4_i32);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let q = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(q[4], q[4]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let q = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(q[usize::MAX], q[usize::MAX]);
}

#[test]
fn test_all_slices() {
    let q = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(&q[0..0], &[]);
    assert_eq!(&q[1..1], &[]);
    assert_eq!(&q[2..2], &[]);
    assert_eq!(&q[3..3], &[]);
    assert_eq!(&q[4..4], &[]);

    assert_eq!(&q[0..1], &[1_i32]);
    assert_eq!(&q[0..2], &[1_i32, 2_i32]);
    assert_eq!(&q[0..3], &[1_i32, 2_i32, 3_i32]);
    assert_eq!(&q[0..4], &[1_i32, 2_i32, 3_i32, 4_i32]);

    assert_eq!(&q[1..2], &[2_i32]);
    assert_eq!(&q[1..3], &[2_i32, 3_i32]);
    assert_eq!(&q[1..4], &[2_i32, 3_i32, 4_i32]);

    assert_eq!(&q[2..3], &[3_i32]);
    assert_eq!(&q[2..4], &[3_i32, 4_i32]);

    assert_eq!(&q[3..4], &[4_i32]);

    assert_eq!(&q[0..], &[1_i32, 2_i32, 3_i32, 4_i32]);
    assert_eq!(&q[1..], &[2_i32, 3_i32, 4_i32]);
    assert_eq!(&q[2..], &[3_i32, 4_i32]);
    assert_eq!(&q[3..], &[4_i32]);
    assert_eq!(&q[4..], &[]);

    assert_eq!(&q[..0], &[]);
    assert_eq!(&q[..1], &[1_i32]);
    assert_eq!(&q[..2], &[1_i32, 2_i32]);
    assert_eq!(&q[..3], &[1_i32, 2_i32, 3_i32]);
    assert_eq!(&q[..4], &[1_i32, 2_i32, 3_i32, 4_i32]);

    assert_eq!(&q[..], &[1_i32, 2_i32, 3_i32, 4_i32]);
}

#[test]
fn test_as_ref() {
    let q = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);
    let q_ref: &[i32; 4] = q.as_ref();

    assert_eq!(q_ref, &[1_i32, 2_i32, 3_i32, 4_i32]);
}

#[test]
fn test_indices_match_components() {
    let q = Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(q[0], q.s);
    assert_eq!(q[1], q.v.x);
    assert_eq!(q[2], q.v.y);
    assert_eq!(q[3], q.v.z);
}
