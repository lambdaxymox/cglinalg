use cglinalg_core::{
    DualQuaternion,
    Quaternion,
};

#[test]
fn test_components1() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );

    assert_eq!(qq[0], 1_i32);
    assert_eq!(qq[1], 2_i32);
    assert_eq!(qq[2], 3_i32);
    assert_eq!(qq[3], 4_i32);
    assert_eq!(qq[4], 5_i32);
    assert_eq!(qq[5], 6_i32);
    assert_eq!(qq[6], 7_i32);
    assert_eq!(qq[7], 8_i32);
}

#[test]
fn test_components2() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );

    assert_eq!(&qq[0..4], &qq.real[..]);
    assert_eq!(&qq[4..8], &qq.dual[..]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );

    assert_eq!(qq[8], qq[8]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );

    assert_eq!(qq[usize::MAX], qq[usize::MAX]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds3() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );

    assert_eq!(&qq[9..], &qq[9..]);
}

#[test]
fn test_all_slices() {
    let qq = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );

    assert_eq!(&qq[0..0], &[]);
    assert_eq!(&qq[1..1], &[]);
    assert_eq!(&qq[2..2], &[]);
    assert_eq!(&qq[3..3], &[]);
    assert_eq!(&qq[4..4], &[]);
    assert_eq!(&qq[5..5], &[]);
    assert_eq!(&qq[6..6], &[]);
    assert_eq!(&qq[7..7], &[]);

    assert_eq!(&qq[0..1], &[1_i32]);
    assert_eq!(&qq[1..2], &[2_i32]);
    assert_eq!(&qq[2..3], &[3_i32]);
    assert_eq!(&qq[3..4], &[4_i32]);
    assert_eq!(&qq[4..5], &[5_i32]);
    assert_eq!(&qq[5..6], &[6_i32]);
    assert_eq!(&qq[6..7], &[7_i32]);
    assert_eq!(&qq[7..8], &[8_i32]);

    assert_eq!(&qq[0..2], &[1_i32, 2_i32]);
    assert_eq!(&qq[1..3], &[2_i32, 3_i32]);
    assert_eq!(&qq[2..4], &[3_i32, 4_i32]);
    assert_eq!(&qq[3..5], &[4_i32, 5_i32]);
    assert_eq!(&qq[4..6], &[5_i32, 6_i32]);
    assert_eq!(&qq[5..7], &[6_i32, 7_i32]);
    assert_eq!(&qq[6..8], &[7_i32, 8_i32]);

    assert_eq!(&qq[0..3], &[1_i32, 2_i32, 3_i32]);
    assert_eq!(&qq[1..4], &[2_i32, 3_i32, 4_i32]);
    assert_eq!(&qq[2..5], &[3_i32, 4_i32, 5_i32]);
    assert_eq!(&qq[3..6], &[4_i32, 5_i32, 6_i32]);
    assert_eq!(&qq[4..7], &[5_i32, 6_i32, 7_i32]);
    assert_eq!(&qq[5..8], &[6_i32, 7_i32, 8_i32]);

    assert_eq!(&qq[0..4], &[1_i32, 2_i32, 3_i32, 4_i32]);
    assert_eq!(&qq[1..5], &[2_i32, 3_i32, 4_i32, 5_i32]);
    assert_eq!(&qq[2..6], &[3_i32, 4_i32, 5_i32, 6_i32]);
    assert_eq!(&qq[3..7], &[4_i32, 5_i32, 6_i32, 7_i32]);
    assert_eq!(&qq[4..8], &[5_i32, 6_i32, 7_i32, 8_i32]);

    assert_eq!(&qq[0..5], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32]);
    assert_eq!(&qq[1..6], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32]);
    assert_eq!(&qq[2..7], &[3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
    assert_eq!(&qq[3..8], &[4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

    assert_eq!(&qq[0..6], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32]);
    assert_eq!(&qq[1..7], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
    assert_eq!(&qq[2..8], &[3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

    assert_eq!(&qq[0..7], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
    assert_eq!(&qq[1..8], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

    assert_eq!(&qq[0..8], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

    assert_eq!(&qq[0..], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
    assert_eq!(&qq[1..], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
    assert_eq!(&qq[2..], &[3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
    assert_eq!(&qq[3..], &[4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
    assert_eq!(&qq[4..], &[5_i32, 6_i32, 7_i32, 8_i32]);
    assert_eq!(&qq[5..], &[6_i32, 7_i32, 8_i32]);
    assert_eq!(&qq[6..], &[7_i32, 8_i32]);
    assert_eq!(&qq[7..], &[8_i32]);
    assert_eq!(&qq[8..], &[]);

    assert_eq!(&qq[..0], &[]);
    assert_eq!(&qq[..1], &[1_i32]);
    assert_eq!(&qq[..2], &[1_i32, 2_i32]);
    assert_eq!(&qq[..3], &[1_i32, 2_i32, 3_i32]);
    assert_eq!(&qq[..4], &[1_i32, 2_i32, 3_i32, 4_i32]);
    assert_eq!(&qq[..5], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32]);
    assert_eq!(&qq[..6], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32]);
    assert_eq!(&qq[..7], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
    assert_eq!(&qq[..8], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

    assert_eq!(&qq[..], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
}
