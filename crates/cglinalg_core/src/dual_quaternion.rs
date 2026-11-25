use crate::quaternion::Quaternion;
use crate::unit::Unit;
use crate::vector::Vector;
use cglinalg_numeric::{
    SimdCast,
    SimdScalar,
    SimdScalarFloat,
    SimdScalarSigned,
};

use core::fmt;
use core::ops;

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DualQuaternion<S> {
    pub real: Quaternion<S>,
    pub dual: Quaternion<S>,
}

impl<S> DualQuaternion<S> {
    /// Construct a new dual quaternion from its real components and its dual components.
    #[inline]
    pub const fn new(qrs: S, qrx: S, qry: S, qrz: S, qds: S, qdx: S, qdy: S, qdz: S) -> Self {
        Self {
            real: Quaternion::new(qrs, qrx, qry, qrz),
            dual: Quaternion::new(qds, qdx, qdy, qdz),
        }
    }

    /// The length of the underlying array storing the dual quaternion components.
    #[inline]
    pub const fn len(&self) -> usize {
        2 * self.real.len()
    }

    /// Tests whether the number of elements in the dual quaternion is zero.
    ///
    /// This function always returns `false`, since a dual quaternion has eight scalar
    /// elements.
    pub const fn is_empty(&self) -> bool {
        self.real.is_empty()
    }

    /// The shape of the underlying array storing the dual quaternion components.
    ///
    /// The shape is the equivalent number of columns and rows of the
    /// array as though it represents a matrix. The order of the descriptions
    /// of the shape of the array is **(rows, columns)**.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (8, 1)
    }

    /// Get a pointer to the underlying array.
    #[inline]
    pub const fn as_ptr(&self) -> *const S {
        self.real.as_ptr()
    }

    /// Get a mutable pointer to the underlying array.
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut S {
        self.real.as_mut_ptr()
    }

    /// Get a slice of the underlying elements of the data type.
    #[inline]
    pub fn as_slice(&self) -> &[S] {
        AsRef::<[S; 8]>::as_ref(self)
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdCast + Copy,
{
    /// Cast a dual quaternion from one type of scalars to another type of scalars.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f32, 2_f32, 3_f32, 4_f32),
    ///     Quaternion::new(5_f32, 6_f32, 7_f32, 8_f32),
    /// );
    /// let expected: Option<DualQuaternion<f64>> = Some(DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::new(5_f64, 6_f64, 7_f64, 8_f64),
    /// ));
    /// let result = dual_quaternion.try_cast::<f64>();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn try_cast<T>(&self) -> Option<DualQuaternion<T>>
    where
        T: SimdCast,
    {
        let qr = self.real.try_cast()?;
        let qd = self.dual.try_cast()?;

        Some(DualQuaternion { real: qr, dual: qd })
    }
}

impl<S> DualQuaternion<S>
where
    S: Copy,
{
    /// Construct a new dual quaternion from its real and dual parts.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::new(5_f64, 6_f64, 7_f64, 8_f64),
    /// );
    ///
    /// assert_eq!(dual_quaternion.real.s,   1_f64);
    /// assert_eq!(dual_quaternion.real.v.x, 2_f64);
    /// assert_eq!(dual_quaternion.real.v.y, 3_f64);
    /// assert_eq!(dual_quaternion.real.v.z, 4_f64);
    /// assert_eq!(dual_quaternion.dual.s,   5_f64);
    /// assert_eq!(dual_quaternion.dual.v.x, 6_f64);
    /// assert_eq!(dual_quaternion.dual.v.y, 7_f64);
    /// assert_eq!(dual_quaternion.dual.v.z, 8_f64);
    /// ```
    #[inline]
    pub fn from_parts(real: Quaternion<S>, dual: Quaternion<S>) -> Self {
        Self { real, dual }
    }

    /// Construct a new dual quaternion from a fill value.
    ///
    /// Every component of the resulting vector will have the same value
    /// supplied by the `value` argument.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let result = DualQuaternion::from_fill(1_f64);
    /// let expected = DualQuaternion::new(1_f64, 1_f64, 1_f64, 1_f64, 1_f64, 1_f64, 1_f64, 1_f64);
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub const fn from_fill(value: S) -> Self {
        Self::new(value, value, value, value, value, value, value, value)
    }

    /// Map an operation on that acts on the components of a quaternion, returning
    /// a dual quaternion whose coordinates are of the new scalar type.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion: DualQuaternion<f32> = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f32, 2_f32, 3_f32, 4_f32),
    ///     Quaternion::new(5_f32, 6_f32, 7_f32, 8_f32),
    /// );
    /// let expected: DualQuaternion<f64> = DualQuaternion::from_parts(
    ///     Quaternion::new(-2_f64, -3_f64, -4_f64, -5_f64),
    ///     Quaternion::new(-6_f64, -7_f64, -8_f64, -9_f64),
    /// );
    /// let result: DualQuaternion<f64> = dual_quaternion.map(|comp| -(comp + 1_f32) as f64);
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn map<T, F>(&self, mut op: F) -> DualQuaternion<T>
    where
        F: FnMut(S) -> T,
    {
        let real = Quaternion::new(
            op(self.real.as_slice()[0]),
            op(self.real.as_slice()[1]), op(self.real.as_slice()[2]), op(self.real.as_slice()[3]),
        );
        let dual = Quaternion::new(
            op(self.dual.as_slice()[0]),
            op(self.dual.as_slice()[1]), op(self.dual.as_slice()[2]), op(self.dual.as_slice()[3]),
        );

        DualQuaternion { real, dual }
    }

    /// Get the real part of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let real = Quaternion::from_parts(1_i32, Vector3::new(2_i32, 3_i32, 4_i32));
    /// let dual = Quaternion::from_parts(5_i32, Vector3::new(6_i32, 7_i32, 8_i32));
    /// let dual_quaternion = DualQuaternion::from_parts(real, dual);
    ///
    /// assert_eq!(dual_quaternion.real(), real);
    /// ```
    #[inline]
    pub fn real(&self) -> Quaternion<S> {
        self.real
    }

    /// Get the dual part of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let real = Quaternion::from_parts(1_i32, Vector3::new(2_i32, 3_i32, 4_i32));
    /// let dual = Quaternion::from_parts(5_i32, Vector3::new(6_i32, 7_i32, 8_i32));
    /// let dual_quaternion = DualQuaternion::from_parts(real, dual);
    ///
    /// assert_eq!(dual_quaternion.dual(), dual);
    /// ```
    #[inline]
    pub fn dual(&self) -> Quaternion<S> {
        self.dual
    }

    #[inline]
    fn as_vector(&self) -> &Vector<S, 8> {
        unsafe {
            &*(self.as_ptr() as *const [S; 8] as *const Vector<S, 8>)
        }
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalar,
{
    /// Returns the unit scalar real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    ///
    /// assert!(unit_rs.is_real());
    /// assert!(!unit_rs.is_dual());
    /// ```
    #[inline]
    pub fn unit_rs() -> Self {
        Self::from_parts(Quaternion::unit_s(), Quaternion::zero())
    }

    /// Return the **x-axis** unit real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    ///
    /// assert!(unit_rx.is_real());
    /// assert!(!unit_rx.is_dual());
    /// ```
    #[inline]
    pub fn unit_rx() -> Self {
        Self::from_parts(Quaternion::unit_x(), Quaternion::zero())
    }

    /// Returns the **y-axis** unit real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    ///
    /// assert!(unit_ry.is_real());
    /// assert!(!unit_ry.is_dual());
    /// ```
    #[inline]
    pub fn unit_ry() -> Self {
        Self::from_parts(Quaternion::unit_y(), Quaternion::zero())
    }

    /// Returns the **z-axis** unit real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    ///
    /// assert!(unit_rz.is_real());
    /// assert!(!unit_rz.is_dual());
    /// ```
    #[inline]
    pub fn unit_rz() -> Self {
        Self::from_parts(Quaternion::unit_z(), Quaternion::zero())
    }

    /// Returns the unit scalar dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    ///
    /// assert!(!unit_ds.is_real());
    /// assert!(unit_ds.is_dual());
    /// ```
    #[inline]
    pub fn unit_ds() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_s())
    }

    /// Return the **x-axis** unit dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    ///
    /// assert!(!unit_dx.is_real());
    /// assert!(unit_dx.is_dual());
    /// ```
    #[inline]
    pub fn unit_dx() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_x())
    }

    /// Returns the **y-axis** unit dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    ///
    /// assert!(!unit_dy.is_real());
    /// assert!(unit_dy.is_dual());
    /// ```
    #[inline]
    pub fn unit_dy() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_y())
    }

    /// Returns the **z-axis** unit dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();
    ///
    /// assert!(!unit_dz.is_real());
    /// assert!(unit_dz.is_dual());
    /// ```
    #[inline]
    pub fn unit_dz() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_z())
    }

    /// Construct a zero dual quaternion.
    ///
    /// A zero dual quaternion is a dual quaternion `zero` such that given another
    /// dual quaternion `qq`
    /// 
    /// ```text
    /// qq + zero == zero + qq = qq
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let zero_dual_quat = DualQuaternion::zero();
    /// let dual_quaternion = DualQuaternion::new(
    ///     1_f64, 2_f64, 3_f64, 4_f64,
    ///     1_f64, 2_f64, 3_f64, 4_f64,
    /// );
    ///
    /// assert_eq!(zero_dual_quat + dual_quaternion, dual_quaternion);
    /// assert_eq!(dual_quaternion + zero_dual_quat, dual_quaternion);
    /// ```
    #[inline]
    pub fn zero() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::zero())
    }

    /// Determine whether a dual quaternion is the zero dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let zero_dual_quat: DualQuaternion<i32> = DualQuaternion::zero();
    /// let real_dual_quat = DualQuaternion::from_real(Quaternion::from_real(1_i32));
    /// let dual_dual_quat = DualQuaternion::from_dual(Quaternion::from_pure(Vector3::new(2_i32, 3_i32, 4_i32)));
    ///
    /// assert!(zero_dual_quat.is_zero());
    /// assert!(!real_dual_quat.is_zero());
    /// assert!(!dual_dual_quat.is_zero());
    ///
    /// let dual_quat = real_dual_quat + dual_dual_quat;
    ///
    /// assert!(!dual_quat.is_zero());
    /// ```
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.real.is_zero() && self.dual.is_zero()
    }

    /// Construct the multiplicative identity dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let identity = DualQuaternion::identity();
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    /// );
    ///
    /// assert_eq!(identity * dual_quaternion, dual_quaternion);
    /// assert_eq!(dual_quaternion * identity, dual_quaternion);
    /// ```
    #[inline]
    pub fn identity() -> Self {
        Self::from_parts(Quaternion::identity(), Quaternion::zero())
    }

    /// Construct the multiplicative identity dual quaternion.
    ///
    /// This is a synonym for [`DualQuaternion::identity`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let one = DualQuaternion::one();
    /// let dual_quaternion = DualQuaternion::from_real(Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64));
    ///
    /// assert_eq!(one * dual_quaternion, dual_quaternion);
    /// assert_eq!(dual_quaternion * one, dual_quaternion);
    /// ```
    #[inline]
    pub fn one() -> Self {
        Self::identity()
    }

    /// Determine whether a dual quaternion is equal to the identity dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let identity: DualQuaternion<f64> = DualQuaternion::identity();
    /// assert!(identity.is_identity());
    ///
    /// let real_unit_x: DualQuaternion<f64> = DualQuaternion::from_real(Quaternion::unit_x());
    /// assert!(!real_unit_x.is_identity());
    ///
    /// let real_unit_y: DualQuaternion<f64> = DualQuaternion::from_real(Quaternion::unit_y());
    /// assert!(!real_unit_y.is_identity());
    ///
    /// let real_unit_z: DualQuaternion<f64> = DualQuaternion::from_real(Quaternion::unit_z());
    /// assert!(!real_unit_z.is_identity());
    ///
    /// let dual_id: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::identity());
    /// assert!(!dual_id.is_identity());
    ///
    /// let dual_unit_x: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::unit_x());
    /// assert!(!dual_unit_x.is_identity());
    ///
    /// let dual_unit_y: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::unit_y());
    /// assert!(!dual_unit_y.is_identity());
    ///
    /// let dual_unit_z: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::unit_z());
    /// assert!(!dual_unit_z.is_identity());
    /// ```
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.real.is_identity() && self.dual.is_zero()
    }

    /// Check whether a dual quaternion is a purely dual quaternion.
    ///
    /// A dual quaternion is a purely dual quaternion if it has zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let pure_dual = DualQuaternion::from_parts(
    ///     Quaternion::from_real(0_f64),
    ///     Quaternion::from_parts(0_f64, Vector3::unit_z()),
    /// );
    ///
    /// assert!(pure_dual.is_dual());
    ///
    /// let not_pure_dual = DualQuaternion::from_parts(
    ///     Quaternion::from_real(1_f64),
    ///     Quaternion::from_parts(0_f64, Vector3::unit_z()),
    /// );
    ///
    /// assert!(!not_pure_dual.is_dual());
    /// ```
    #[inline]
    pub fn is_dual(&self) -> bool {
        self.real.is_zero()
    }

    /// Check whether a dual quaternion is a real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let real_dual_quat = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(2_f64, 3_f64, 4_f64)),
    ///     Quaternion::zero(),
    /// );
    ///
    /// assert!(real_dual_quat.is_real());
    ///
    /// let not_real_dual_quat = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(2_f64, 3_f64, 4_f64)),
    ///     Quaternion::identity(),
    /// );
    ///
    /// assert!(!not_real_dual_quat.is_real());
    /// ```
    #[inline]
    pub fn is_real(&self) -> bool {
        self.dual.is_zero()
    }

    /// Construct a real-only dual quaternion from a quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_real(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    ///
    /// assert!(dual_quaternion.is_real());
    /// assert!(!dual_quaternion.is_dual());
    /// ```
    #[inline]
    pub fn from_real(real: Quaternion<S>) -> Self {
        Self::from_parts(real, Quaternion::zero())
    }

    /// Construct a purely dual quaternion from a quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_dual(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    ///
    /// assert!(dual_quaternion.is_dual());
    /// assert!(!dual_quaternion.is_real());
    /// ```
    #[inline]
    pub fn from_dual(dual: Quaternion<S>) -> Self {
        Self::from_parts(Quaternion::zero(), dual)
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalar,
{
    /// Construct a new dual quaternion from a unit rotation quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn from_rotation(rotation: Unit<Quaternion<S>>) -> Self {
        Self::from_real(rotation.into_inner())
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalarSigned,
{
    /// Compute the star conjugate of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let result = dual_quaternion.conjugate_star();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_star(&self) -> Self {
        Self::from_parts(self.real.conjugate(), self.dual.conjugate())
    }

    /// Compute the quat conjugate of a dual quaternion, replacing the original value
    /// with the quaternion conjugated one.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    ///
    /// assert_ne!(result, expected);
    ///
    /// result.conjugate_star_mut();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_star_mut(&mut self) {
        self.real.conjugate_mut();
        self.dual.conjugate_mut();
    }

    /// Compute the bar conjugate of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let result = dual_quaternion.conjugate_bar();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_bar(&self) -> Self {
        Self::from_parts(self.real, -self.dual)
    }

    /// Compute the bar conjugate of a dual quaternion, replacing the original value
    /// with the bar conjugated one.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    ///
    /// assert_ne!(result, expected);
    ///
    /// result.conjugate_bar_mut();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_bar_mut(&mut self) {
        self.dual = -self.dual;
    }

    /// Compute the cross conjugate of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let result = dual_quaternion.conjugate_cross();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_cross(&self) -> Self {
        Self::from_parts(self.real.conjugate(), -self.dual.conjugate())
    }

    /// Compute the cross conjugate of a dual quaternion, replacing the original value
    /// with the cross conjugated one.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    ///
    /// assert_ne!(result, expected);
    ///
    /// result.conjugate_cross_mut();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_cross_mut(&mut self) {
        self.real.conjugate_mut();
        self.dual = -self.dual.conjugate();
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalar,
{
    /// Computes the squared real semi-norm of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn real_norm_squared(&self) -> S {
        self.real.norm_squared()
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    /// Computes the real semi-norm of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn real_norm(&self) -> S {
        self.real.norm()
    }

    /// Normalizes a dual quaternion to a unit dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn normalize(&self) -> Self {
        let norm_real = self.real.norm();

        Self::from_parts(self.real / norm_real, self.dual / norm_real)
    }

    /// Normalizes a dual quaternion to a unit dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn normalize_mut(&mut self) -> S {
        let norm_real = self.real.norm();

        self.real /= norm_real;
        self.dual /= norm_real;

        norm_real
    }

    /// Attempt to normalize a dual quaternion, but give up if the real semi-norm is too small.
    ///
    /// If the real semi-norm of the dual quaternion is smaller than the threshold `threshold`, the
    /// function returns `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn try_normalize(&self, threshold: S) -> Option<Self> {
        let norm_real = self.real.norm();
        if norm_real <= threshold { None } else { Some(self.normalize()) }
    }

    /// Attempt to normalize a dual quaternion in place, but give up if the real semi-norm is too
    /// small.
    ///
    /// If the real semi-norm of the dual quaternion is smaller than the threshold `threshold`, the
    /// function does not mutate `self` and returns `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn try_normalize_mut(&mut self, threshold: S) -> Option<S> {
        let norm_real = self.real.norm();
        if norm_real <= threshold { None } else { Some(self.normalize_mut()) }
    }

    /// Returns `true` if the elements of a dual quaternion are all finite.
    /// Otherwise, it returns `false`.
    ///
    /// A dual quaternion is finite when all of its elements are finite.
    ///
    /// # Examples (Finite Dual Quaternion)
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64,   2_f64,   3_f64,   4_f64),
    ///     Quaternion::new(0.1_f64, 0.2_f64, 0.3_f64, 0.4_f64),
    /// );
    ///
    /// assert!(dual_quaternion.is_finite());
    /// ```
    ///
    /// # Examples (Not A Finite Dual Quaternion)
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64,   <f64>::NAN, <f64>::NEG_INFINITY, 4_f64),
    ///     Quaternion::new(0.1_f64, 0.2_f64,    0.3_f64,             0.4_f64),
    /// );
    ///
    /// assert!(!dual_quaternion.is_finite());
    /// ```
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.real.is_finite() && self.dual.is_finite()
    }

    /// Determine whether a dual quaternion is invertible.
    ///
    /// If the dual quaternion `self` has zero real semi-norm, it does not have an
    /// inverse. In this case the function return `None`. Otherwise, it returns
    /// the inverse of `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn is_invertible(&self) -> bool {
        self.is_invertible_eps(S::default_epsilon())
    }

    #[inline]
    fn is_invertible_eps(&self, threshold: S) -> bool {
        self.real_norm_squared() >= threshold * threshold
    }

    /// Compute the inverse of a dual quaternion.
    ///
    /// # Safety
    ///
    /// Panics if the dual quaternion is not invertible.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn inverse(&self) -> Self {
        self.try_inverse().unwrap()
    }

    /// Compute the inverse of a dual quaternion.
    ///
    /// If the dual quaternion `self` has zero real semi-norm, it does not have an
    /// inverse. In this case the function return `None`. Otherwise, it returns
    /// the inverse of `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn try_inverse(&self) -> Option<Self> {
        let inverse_real = self.real.try_inverse()?;
        let inverse_dual = -inverse_real * self.dual * inverse_real;

        Some(Self::from_parts(inverse_real, inverse_dual))
    }

    /// Linearly interpolate between two dual quaternions.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn lerp(&self, other: &Self, amount: S) -> Self {
        self + (other - self) * amount
    }

    /// Compute the normalized linear interpolation between two dual quaternions.
    ///
    /// # Examples
    ///
    /// ```
    /// ```
    #[inline]
    pub fn nlerp(&self, other: &Self, amount: S) -> Self {
        (self * (S::one() - amount) + other * amount).normalize()
    }
}

impl<S> AsRef<[S; 8]> for DualQuaternion<S> {
    #[inline]
    fn as_ref(&self) -> &[S; 8] {
        unsafe { &*(self.real.as_ptr() as *const [S; 8]) }
    }
}

impl<S> AsRef<[[S; 4]; 2]> for DualQuaternion<S> {
    #[inline]
    fn as_ref(&self) -> &[[S; 4]; 2] {
        unsafe { &*(self.real.as_ptr() as *const [[S; 4]; 2]) }
    }
}

impl<S> AsRef<(S, S, S, S, S, S, S, S)> for DualQuaternion<S> {
    #[inline]
    fn as_ref(&self) -> &(S, S, S, S, S, S, S, S) {
        unsafe { &*(self.real.as_ptr() as *const (S, S, S, S, S, S, S, S)) }
    }
}

impl<S> AsMut<[S; 8]> for DualQuaternion<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut [S; 8] {
        unsafe { &mut *(self.real.as_mut_ptr() as *mut [S; 8]) }
    }
}

impl<S> AsMut<[[S; 4]; 2]> for DualQuaternion<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut [[S; 4]; 2] {
        unsafe { &mut *(self.real.as_mut_ptr() as *mut [[S; 4]; 2]) }
    }
}

impl<S> AsMut<(S, S, S, S, S, S, S, S)> for DualQuaternion<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut (S, S, S, S, S, S, S, S) {
        unsafe { &mut *(self.real.as_mut_ptr() as *mut (S, S, S, S, S, S, S, S)) }
    }
}

impl<S> ops::Index<usize> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = S;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::Range<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::Range<usize>) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::RangeTo<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::RangeTo<usize>) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::RangeFrom<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::RangeFrom<usize>) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::RangeFull> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::RangeFull) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::IndexMut<usize> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut S {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::Range<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::Range<usize>) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::RangeTo<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::RangeTo<usize>) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::RangeFrom<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::RangeFrom<usize>) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::RangeFull> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::RangeFull) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> Default for DualQuaternion<S>
where
    S: SimdScalar,
{
    fn default() -> Self {
        Self {
            real: Quaternion::default(),
            dual: Quaternion::default(),
        }
    }
}

impl<S> From<(S, S, S, S, S, S, S, S)> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: (S, S, S, S, S, S, S, S)) -> DualQuaternion<S> {
        DualQuaternion::new(v.0, v.1, v.2, v.3, v.4, v.5, v.6, v.7)
    }
}

impl<S> From<[S; 8]> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: [S; 8]) -> DualQuaternion<S> {
        DualQuaternion::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
    }
}

impl<S> From<&(S, S, S, S, S, S, S, S)> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &(S, S, S, S, S, S, S, S)) -> DualQuaternion<S> {
        DualQuaternion::new(v.0, v.1, v.2, v.3, v.4, v.5, v.6, v.7)
    }
}

impl<S> From<&[S; 8]> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &[S; 8]) -> DualQuaternion<S> {
        DualQuaternion::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
    }
}

impl<'a, S> From<&'a [S; 8]> for &'a DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &'a [S; 8]) -> &'a DualQuaternion<S> {
        unsafe { &*(v as *const [S; 8] as *const DualQuaternion<S>) }
    }
}

impl<'a, S> From<&'a (S, S, S, S, S, S, S, S)> for &'a DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &'a (S, S, S, S, S, S, S, S)) -> &'a DualQuaternion<S> {
        unsafe { &*(v as *const (S, S, S, S, S, S, S, S) as *const DualQuaternion<S>) }
    }
}

impl<S> fmt::Display for DualQuaternion<S>
where
    S: fmt::Display,
{
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        writeln!(
            formatter,
            "({}) + ({}) * eps",
            self.real, self.dual,
        )
    }
}

impl<S> ops::Neg for DualQuaternion<S>
where
    S: SimdScalarSigned,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn neg(self) -> Self::Output {
        DualQuaternion::from_parts(-self.real, -self.dual)
    }
}

impl<S> ops::Neg for &DualQuaternion<S>
where
    S: SimdScalarSigned,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn neg(self) -> Self::Output {
        DualQuaternion::from_parts(-self.real, -self.dual)
    }
}

impl<S> ops::Add<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<S> ops::Add<DualQuaternion<S>> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<S> ops::Add<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: &DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<'a, 'b, S> ops::Add<&'b DualQuaternion<S>> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: &'b DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<S> ops::Sub<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<S> ops::Sub<DualQuaternion<S>> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<S> ops::Sub<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: &DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<'a, 'b, S> ops::Sub<&'b DualQuaternion<S>> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: &'b DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<S> ops::Mul<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<S> ops::Mul<S> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<S> ops::Mul<&S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: &S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<'a, 'b, S> ops::Mul<&'b S> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: &'b S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<S> ops::Mul<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            self.real * other.real,
            self.real * other.dual + self.dual * other.real,
        )
    }
}

impl<S> ops::Mul<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: &DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            self.real * &other.real,
            self.real * &other.dual + self.dual * &other.real,
        )
    }
}

impl<S> ops::Mul<DualQuaternion<S>> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            &self.real * other.real,
            &self.real * other.dual + &self.dual * other.real,
        )
    }
}

impl<'a, 'b, S> ops::Mul<&'b DualQuaternion<S>> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: &'b DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            &self.real * &other.real,
            &self.real * &other.dual + &self.dual * &other.real,
        )
    }
}

macro_rules! impl_scalar_dual_quaternion_mul_ops {
    ($($Lhs:ty),* $(,)*) => {$(
        impl ops::Mul<DualQuaternion<$Lhs>> for $Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }

        impl ops::Mul<&DualQuaternion<$Lhs>> for $Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: &DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }

        impl ops::Mul<DualQuaternion<$Lhs>> for &$Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }

        impl<'a, 'b> ops::Mul<&'b DualQuaternion<$Lhs>> for &'a $Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: &'b DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }
    )*}
}

impl_scalar_dual_quaternion_mul_ops!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64);

impl<S> ops::Div<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<S> ops::Div<S> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<S> ops::Div<&S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: &S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<'a, 'b, S> ops::Div<&'b S> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: &'b S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<S> ops::Rem<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real % other, self.dual % other)
    }
}

impl<S> ops::Rem<S> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real % other, self.dual % other)
    }
}

impl<S> ops::Rem<&S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: &S) -> Self::Output {
        DualQuaternion::from_parts(self.real % *other, self.dual % *other)
    }
}

impl<'a, 'b, S> ops::Rem<&'b S> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: &'b S) -> Self::Output {
        DualQuaternion::from_parts(self.real % *other, self.dual % *other)
    }
}

impl<S> ops::AddAssign<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn add_assign(&mut self, other: DualQuaternion<S>) {
        self.real += other.real;
        self.dual += other.dual;
    }
}

impl<S> ops::AddAssign<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn add_assign(&mut self, other: &DualQuaternion<S>) {
        self.real += &other.real;
        self.dual += &other.dual;
    }
}

impl<S> ops::SubAssign<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn sub_assign(&mut self, other: DualQuaternion<S>) {
        self.real -= other.real;
        self.dual -= other.dual;
    }
}

impl<S> ops::SubAssign<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn sub_assign(&mut self, other: &DualQuaternion<S>) {
        self.real -= &other.real;
        self.dual -= &other.dual;
    }
}

impl<S> ops::MulAssign<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn mul_assign(&mut self, other: S) {
        self.real *= other;
        self.dual *= other;
    }
}

impl<S> ops::DivAssign<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn div_assign(&mut self, other: S) {
        self.real /= other;
        self.dual /= other;
    }
}

impl<S> ops::RemAssign<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn rem_assign(&mut self, other: S) {
        self.real %= other;
        self.dual %= other;
    }
}

impl<S> approx_cmp::AbsDiffEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type Tolerance = Vector<<S as approx_cmp::AbsDiffEq>::Tolerance, 8>;

    #[inline]
    fn abs_diff_eq(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> bool {
        approx_cmp::AbsDiffEq::abs_diff_eq(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::AbsDiffAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllTolerance = <S as approx_cmp::AbsDiffAllEq>::AllTolerance;

    #[inline]
    fn abs_diff_all_eq(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> bool {
        approx_cmp::AbsDiffAllEq::abs_diff_all_eq(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::AssertAbsDiffEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type DebugAbsDiff = Vector<<S as approx_cmp::AssertAbsDiffEq>::DebugAbsDiff, 8>;
    type DebugTolerance = Vector<<S as approx_cmp::AssertAbsDiffEq>::DebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff(&self, other: &Self) -> Self::DebugAbsDiff {
        approx_cmp::AssertAbsDiffEq::debug_abs_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_abs_diff_tolerance(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertAbsDiffEq::debug_abs_diff_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::AssertAbsDiffAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllDebugTolerance = Vector<<S as approx_cmp::AssertAbsDiffAllEq>::AllDebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff_all_tolerance(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertAbsDiffAllEq::debug_abs_diff_all_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::RelativeEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type Tolerance = Vector<<S as approx_cmp::RelativeEq>::Tolerance, 8>;

    #[inline]
    fn relative_eq(&self, other: &Self, max_abs_diff: &Self::Tolerance, max_relative: &Self::Tolerance) -> bool {
        approx_cmp::RelativeEq::relative_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_relative)
    }
}

impl<S> approx_cmp::RelativeAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllTolerance = <S as approx_cmp::RelativeAllEq>::AllTolerance;

    #[inline]
    fn relative_all_eq(&self, other: &Self, max_abs_diff: &Self::AllTolerance, max_relative: &Self::AllTolerance) -> bool {
        approx_cmp::RelativeAllEq::relative_all_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_relative)
    }
}

impl<S> approx_cmp::AssertRelativeEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type DebugAbsDiff = Vector<<S as approx_cmp::AssertRelativeEq>::DebugAbsDiff, 8>;
    type DebugTolerance = Vector<<S as approx_cmp::AssertRelativeEq>::DebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff(&self, other: &Self) -> Self::DebugAbsDiff {
        approx_cmp::AssertRelativeEq::debug_abs_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_abs_diff_tolerance(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertRelativeEq::debug_abs_diff_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_relative_tolerance(&self, other: &Self, max_relative: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertRelativeEq::debug_relative_tolerance(self.as_vector(), other.as_vector(), max_relative)
    }
}

impl<S> approx_cmp::AssertRelativeAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllDebugTolerance = Vector<<S as approx_cmp::AssertRelativeAllEq>::AllDebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff_all_tolerance(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertRelativeAllEq::debug_abs_diff_all_tolerance(self.as_vector(), &other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_relative_all_tolerance(&self, other: &Self, max_relative: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertRelativeAllEq::debug_relative_all_tolerance(self.as_vector(), other.as_vector(), max_relative)
    }
}

impl<S> approx_cmp::UlpsEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type Tolerance = Vector<<S as approx_cmp::UlpsEq>::Tolerance, 8>;
    type UlpsTolerance = Vector<<S as approx_cmp::UlpsEq>::UlpsTolerance, 8>;

    #[inline]
    fn ulps_eq(&self, other: &Self, max_abs_diff: &Self::Tolerance, max_ulps: &Self::UlpsTolerance) -> bool {
        approx_cmp::UlpsEq::ulps_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_ulps)
    }
}

impl<S> approx_cmp::UlpsAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllTolerance = <S as approx_cmp::UlpsAllEq>::AllTolerance;
    type AllUlpsTolerance = <S as approx_cmp::UlpsAllEq>::AllUlpsTolerance;

    #[inline]
    fn ulps_all_eq(&self, other: &Self, max_abs_diff: &Self::AllTolerance, max_ulps: &Self::AllUlpsTolerance) -> bool {
        approx_cmp::UlpsAllEq::ulps_all_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_ulps)
    }
}

impl<S> approx_cmp::AssertUlpsEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type DebugAbsDiff = Vector<<S as approx_cmp::AssertUlpsEq>::DebugAbsDiff, 8>;
    type DebugUlpsDiff = Vector<<S as approx_cmp::AssertUlpsEq>::DebugUlpsDiff, 8>;
    type DebugTolerance = Vector<<S as approx_cmp::AssertUlpsEq>::DebugTolerance, 8>;
    type DebugUlpsTolerance = Vector<<S as approx_cmp::AssertUlpsEq>::DebugUlpsTolerance, 8>;

    #[inline]
    fn debug_abs_diff(&self, other: &Self) -> Self::DebugAbsDiff {
        approx_cmp::AssertUlpsEq::debug_abs_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_ulps_diff(&self, other: &Self) -> Self::DebugUlpsDiff {
        approx_cmp::AssertUlpsEq::debug_ulps_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_abs_diff_tolerance(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertUlpsEq::debug_abs_diff_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_ulps_tolerance(&self, other: &Self, max_ulps: &Self::UlpsTolerance) -> Self::DebugUlpsTolerance {
        approx_cmp::AssertUlpsEq::debug_ulps_tolerance(self.as_vector(), other.as_vector(), max_ulps)
    }
}

impl<S> approx_cmp::AssertUlpsAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllDebugTolerance = Vector<<S as approx_cmp::AssertUlpsAllEq>::AllDebugTolerance, 8>;
    type AllDebugUlpsTolerance = Vector<<S as approx_cmp::AssertUlpsAllEq>::AllDebugUlpsTolerance, 8>;

    #[inline]
    fn debug_abs_diff_all_tolerance(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertUlpsAllEq::debug_abs_diff_all_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_ulps_all_tolerance(&self, other: &Self, max_ulps: &Self::AllUlpsTolerance) -> Self::AllDebugUlpsTolerance {
        approx_cmp::AssertUlpsAllEq::debug_ulps_all_tolerance(self.as_vector(), other.as_vector(), max_ulps)
    }
}

impl<S> ops::Neg for Unit<DualQuaternion<S>>
where
    S: SimdScalarFloat,
{
    type Output = Unit<DualQuaternion<S>>;

    #[inline]
    fn neg(self) -> Self::Output {
        Unit::from_value_unchecked(-self.into_inner())
    }
}

impl<S> ops::Neg for &Unit<DualQuaternion<S>>
where
    S: SimdScalarFloat,
{
    type Output = Unit<DualQuaternion<S>>;

    #[inline]
    fn neg(self) -> Self::Output {
        Unit::from_value_unchecked(-self.into_inner())
    }
}

const _: () = {
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<[f32; 8]>());
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<(f32, f32, f32, f32, f32, f32, f32, f32)>());
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<[[f32; 4]; 2]>());
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<Vector<f32, 8>>());

    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<[f32; 8]>());
    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<(f32, f32, f32, f32, f32, f32, f32, f32)>());
    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<[[f32; 4]; 2]>());
    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<Vector<f32, 8>>());
};
