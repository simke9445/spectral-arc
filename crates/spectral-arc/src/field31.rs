//! Mersenne prime field $\mathbb{F}_{2^{31}-1}$ arithmetic, 16-byte single-register SIMD
//! buckets (ARM64 NEON / x86_64 SSE2 / portable scalar), closed-form 29-squaring square roots,
//! and Bipartite 2-Hash Degree-2 Berlekamp–Massey Hankel peeling.

/// The 8th Mersenne prime: $q = 2^{31} - 1 = 2{,}147{,}483{,}647 \equiv 3 \pmod 4$.
pub const Q31: u32 = (1u32 << 31) - 1;

/// Multiplicative inverse of $2$ modulo $2^{31}-1$: $2^{-1} \equiv 2^{30} \pmod{Q_{31}}$.
pub const INV2: u32 = 1u32 << 30;

/// Exact reduction to canonical representative in `[0, Q31 - 1]`.
#[inline(always)]
pub const fn reduce_exact(x: u32) -> u32 {
    let r = (x & Q31) + (x >> 31);
    if r >= Q31 { r - Q31 } else { r }
}

/// Canonical addition in $\mathbb{F}_{2^{31}-1}$.
#[inline(always)]
pub const fn add_mod(a: u32, b: u32) -> u32 {
    let s = a + b;
    let r = (s & Q31) + (s >> 31);
    if r >= Q31 { r - Q31 } else { r }
}

/// Canonical subtraction in $\mathbb{F}_{2^{31}-1}$.
#[inline(always)]
pub const fn sub_mod(a: u32, b: u32) -> u32 {
    if a >= b { a - b } else { Q31 - (b - a) }
}

/// Canonical multiplication in $\mathbb{F}_{2^{31}-1}$ using native 64-bit `MUL`.
#[inline(always)]
pub const fn mul_mod(a: u32, b: u32) -> u32 {
    let prod = (a as u64) * (b as u64);
    let lo = (prod as u32) & Q31;
    let hi = (prod >> 31) as u32;
    let s = lo + hi;
    let r = (s & Q31) + (s >> 31);
    if r >= Q31 { r - Q31 } else { r }
}

/// Branchless hot-path multiplication in $\mathbb{F}_{2^{31}-1}$.
///
/// For all `a <= Q31` and `b <= Q31`, `a * b <= (2^31 - 1)^2`, so `hi <= 2^31 - 2`
/// and `lo + hi <= 2^32 - 3`. Therefore `(s & Q31) + (s >> 31)` is mathematically
/// guaranteed to be `<= Q31` (never `Q31 + 1`), ensuring `Q31 - res` never underflows.
#[inline(always)]
pub fn mul_lazy(a: u32, b: u32) -> u32 {
    debug_assert!(a <= Q31 && b <= Q31);
    let prod = (a as u64) * (b as u64);
    let lo = (prod as u32) & Q31;
    let hi = (prod >> 31) as u32;
    let s = lo + hi;
    (s & Q31) + (s >> 31)
}

/// Branchless lazy addition maintaining the invariant `acc <= Q31 + 1` for all `v <= Q31`.
///
/// Since `acc + v <= (2^31) + (2^31 - 1) = u32::MAX`, the sum never overflows `u32`.
#[inline(always)]
pub const fn add_lazy(acc: u32, v: u32) -> u32 {
    let s = acc + v;
    (s & Q31) + (s >> 31)
}

/// Binary exponentiation in $\mathbb{F}_{2^{31}-1}$.
pub const fn pow_mod(mut base: u32, mut exp: u32) -> u32 {
    let mut res = 1u32;
    base = reduce_exact(base);
    while exp > 0 {
        if (exp & 1) == 1 {
            res = mul_mod(res, base);
        }
        base = mul_mod(base, base);
        exp >>= 1;
    }
    res
}

/// Multiplicative inverse $a^{-1} = a^{Q_{31} - 2} \pmod{Q_{31}}$ via Fermat's Little Theorem.
#[inline]
pub const fn inv_mod(a: u32) -> u32 {
    debug_assert!(a != 0 && a < Q31);
    pow_mod(a, Q31 - 2)
}

/// Closed-form square root in $\mathbb{F}_{2^{31}-1}$.
///
/// Because $q = 2^{31}-1 \equiv 3 \pmod 4$, $(q+1)/4 = 2^{29}$, so
/// $\sqrt{d} = d^{2^{29}} \pmod q$ — literally 29 squarings with zero extra multiplies.
/// Returns `None` if `d` is a quadratic non-residue.
#[inline]
pub const fn sqrt_mod(d: u32) -> Option<u32> {
    let d = reduce_exact(d);
    if d == 0 {
        return Some(0);
    }
    let mut r = d;
    let mut i = 0;
    while i < 29 {
        r = mul_mod(r, r);
        i += 1;
    }
    if mul_mod(r, r) == d { Some(r) } else { None }
}

/// Decodes a field element to a balanced signed integer in `[-(Q31-1)/2, +(Q31-1)/2]`.
#[inline(always)]
pub const fn decode_signed(v: u32) -> i64 {
    let v = reduce_exact(v);
    if v <= Q31 / 2 {
        v as i64
    } else {
        -((Q31 - v) as i64)
    }
}

/// Encodes a signed delta into $\mathbb{F}_{2^{31}-1}$.
#[inline(always)]
pub const fn encode_signed(v: i64) -> u32 {
    let q = Q31 as u64;
    if v >= 0 {
        ((v as u64) % q) as u32
    } else {
        let abs = (v.unsigned_abs() % q) as u32;
        if abs == 0 { 0 } else { Q31 - abs }
    }
}

/// A 16-byte bucket storing four Newton power sums `[S0, S1, S2, S3]` in $\mathbb{F}_{2^{31}-1}$.
///
/// Fits inside one single 128-bit SIMD register (`uint32x4_t` on ARM64 NEON, `__m128i` on x86_64 SSE2).
#[repr(C, align(16))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Bucket31 {
    /// Power sums `(S0, S1, S2, S3)` with lazy invariant `s[i] <= Q31 + 1`.
    pub s: [u32; 4],
}

impl Bucket31 {
    /// Adds `[v0, v1, v2, v3]` (`v_i <= Q31`) into this bucket using a branchless 128-bit SIMD fold.
    #[inline(always)]
    pub fn add_powers(&mut self, vals: [u32; 4]) {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `self.s` is 16-byte aligned and holds 4 `u32` elements; `vals` holds 4 `u32` elements.
        unsafe {
            use core::arch::aarch64::*;
            let q = vdupq_n_u32(Q31);
            let a = vld1q_u32(self.s.as_ptr());
            let v = vld1q_u32(vals.as_ptr());
            let s = vaddq_u32(a, v);
            let carry = vshrq_n_u32(s, 31);
            let r = vaddq_u32(vandq_u32(s, q), carry);
            vst1q_u32(self.s.as_mut_ptr(), r);
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        // SAFETY: SSE2 is guaranteed on all x86_64 targets; `self.s` is 16-byte aligned.
        unsafe {
            use core::arch::x86_64::*;
            let q = _mm_set1_epi32(Q31 as i32);
            let a = _mm_load_si128(self.s.as_ptr().cast::<__m128i>());
            let v = _mm_loadu_si128(vals.as_ptr().cast::<__m128i>());
            let s = _mm_add_epi32(a, v);
            let r = _mm_add_epi32(_mm_and_si128(s, q), _mm_srli_epi32(s, 31));
            _mm_store_si128(self.s.as_mut_ptr().cast::<__m128i>(), r);
        }
        #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
        {
            self.add_powers_scalar(vals);
        }
    }

    /// Portable scalar equivalent of [`Self::add_powers`] (also used under Miri and equivalence tests).
    #[inline(always)]
    pub fn add_powers_scalar(&mut self, vals: [u32; 4]) {
        self.s[0] = add_lazy(self.s[0], vals[0]);
        self.s[1] = add_lazy(self.s[1], vals[1]);
        self.s[2] = add_lazy(self.s[2], vals[2]);
        self.s[3] = add_lazy(self.s[3], vals[3]);
    }

    /// Merges another bucket into `self` modulo $Q_{31}$ using a branchless SIMD lazy fold.
    #[inline(always)]
    pub fn merge_from(&mut self, other: &Self) {
        // For every `x <= Q31 + 1`, `(x & Q31) + (x >> 31) <= Q31`, preserving `self.s[i] <= Q31 + 1`.
        let v = [
            (other.s[0] & Q31) + (other.s[0] >> 31),
            (other.s[1] & Q31) + (other.s[1] >> 31),
            (other.s[2] & Q31) + (other.s[2] >> 31),
            (other.s[3] & Q31) + (other.s[3] >> 31),
        ];
        self.add_powers(v);
    }

    /// Reduces all 4 lanes to exact canonical form in `[0, Q31 - 1]`.
    #[inline(always)]
    pub fn canonicalize(&mut self) {
        self.s[0] = reduce_exact(self.s[0]);
        self.s[1] = reduce_exact(self.s[1]);
        self.s[2] = reduce_exact(self.s[2]);
        self.s[3] = reduce_exact(self.s[3]);
    }

    /// Returns `true` iff all 4 power sums are zero.
    #[inline(always)]
    pub const fn is_zero(&self) -> bool {
        (self.s[0] | self.s[1] | self.s[2] | self.s[3]) == 0
    }

    /// Subtracts `delta * (1, id, id^2, id^3)` from a canonicalized bucket during peeling.
    #[inline]
    pub fn peel_item(&mut self, id: u32, delta: i64) {
        let neg_d = encode_signed(-delta);
        let p2 = mul_mod(id, id);
        let p3 = mul_mod(p2, id);
        self.s[0] = add_mod(self.s[0], neg_d);
        self.s[1] = add_mod(self.s[1], mul_mod(neg_d, id));
        self.s[2] = add_mod(self.s[2], mul_mod(neg_d, p2));
        self.s[3] = add_mod(self.s[3], mul_mod(neg_d, p3));
    }
}

/// Branchless SIMD merge-and-zero of an entire bucket bank (`dst[i] += src[i] mod Q31; src[i] = 0`).
///
/// Exploits the lazy-fold invariant: for any `x <= Q31 + 1`, `(x & Q31) + (x >> 31) <= Q31`,
/// so `dst + v <= 2^32 - 1` never overflows `u32` and the folded result stays `<= Q31 + 1`.
/// Eliminates ~98K scalar branches per 12-thread epoch settlement and runs at 4 buckets/iter
/// on ARM64 NEON and 256-bit AVX2 (2 buckets per YMM vector, auto-dispatched at runtime on x86_64).
#[inline]
pub(crate) fn merge_and_zero_slice(dst: &mut [Bucket31], src: &mut [Bucket31]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `dst` and `src` are disjoint `&mut [Bucket31]` of equal length `n`, 16-byte aligned.
    unsafe {
        use core::arch::aarch64::*;
        let n = dst.len();
        let q = vdupq_n_u32(Q31);
        let zero = vdupq_n_u32(0);
        let mut dp = dst.as_mut_ptr().cast::<u32>();
        let mut sp = src.as_mut_ptr().cast::<u32>();
        let mut i = 0usize;
        while i + 4 <= n {
            macro_rules! merge_one {
                ($off:expr) => {{
                    let b = vld1q_u32(sp.add($off));
                    vst1q_u32(sp.add($off), zero);
                    let a = vld1q_u32(dp.add($off));
                    let v = vaddq_u32(vandq_u32(b, q), vshrq_n_u32(b, 31));
                    let s = vaddq_u32(a, v);
                    let r = vaddq_u32(vandq_u32(s, q), vshrq_n_u32(s, 31));
                    vst1q_u32(dp.add($off), r);
                }};
            }
            merge_one!(0);
            merge_one!(4);
            merge_one!(8);
            merge_one!(12);
            dp = dp.add(16);
            sp = sp.add(16);
            i += 4;
        }
        while i < n {
            let b = vld1q_u32(sp);
            vst1q_u32(sp, zero);
            let a = vld1q_u32(dp);
            let v = vaddq_u32(vandq_u32(b, q), vshrq_n_u32(b, 31));
            let s = vaddq_u32(a, v);
            let r = vaddq_u32(vandq_u32(s, q), vshrq_n_u32(s, 31));
            vst1q_u32(dp, r);
            dp = dp.add(4);
            sp = sp.add(4);
            i += 1;
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        #[cfg(target_feature = "avx2")]
        // SAFETY: `avx2` is enabled at compile time.
        unsafe {
            merge_and_zero_slice_avx2(dst, src);
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature check confirmed AVX2 support.
                unsafe {
                    merge_and_zero_slice_avx2(dst, src);
                }
            } else {
                // SAFETY: SSE2 is baseline on all x86_64 targets.
                unsafe {
                    merge_and_zero_slice_sse2(dst, src);
                }
            }
        }
    }

    #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    {
        for (d, s) in dst.iter_mut().zip(src.iter_mut()) {
            let v = [
                (s.s[0] & Q31) + (s.s[0] >> 31),
                (s.s[1] & Q31) + (s.s[1] >> 31),
                (s.s[2] & Q31) + (s.s[2] >> 31),
                (s.s[3] & Q31) + (s.s[3] >> 31),
            ];
            s.s = [0; 4];
            d.add_powers_scalar(v);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn merge_and_zero_slice_avx2(dst: &mut [Bucket31], src: &mut [Bucket31]) {
    use core::arch::x86_64::*;
    let n = dst.len();
    // SAFETY: Function requires AVX2 via `#[target_feature(enable = "avx2")]`.
    // `#[allow(unused_unsafe)]` preserves MSRV 1.85 compatibility where these intrinsics were `unsafe fn`.
    #[allow(unused_unsafe)]
    let (q, zero) = unsafe { (_mm256_set1_epi32(Q31 as i32), _mm256_setzero_si256()) };
    let mut dp = dst.as_mut_ptr().cast::<__m256i>();
    let mut sp = src.as_mut_ptr().cast::<__m256i>();
    let mut i = 0usize;
    // Process 4 buckets (64 bytes = 2 YMM vectors = 16 u32 lanes) per iteration.
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`, each `__m256i` spans 2 `Bucket31`s (32 bytes); unaligned load/store
        // handles 16-byte-aligned slices at full aligned speed when 32-byte aligned.
        unsafe {
            let b0 = _mm256_loadu_si256(sp);
            let b1 = _mm256_loadu_si256(sp.add(1));
            _mm256_storeu_si256(sp, zero);
            _mm256_storeu_si256(sp.add(1), zero);

            let a0 = _mm256_loadu_si256(dp);
            let a1 = _mm256_loadu_si256(dp.add(1));

            let v0 = _mm256_add_epi32(_mm256_and_si256(b0, q), _mm256_srli_epi32(b0, 31));
            let v1 = _mm256_add_epi32(_mm256_and_si256(b1, q), _mm256_srli_epi32(b1, 31));
            let s0 = _mm256_add_epi32(a0, v0);
            let s1 = _mm256_add_epi32(a1, v1);
            let r0 = _mm256_add_epi32(_mm256_and_si256(s0, q), _mm256_srli_epi32(s0, 31));
            let r1 = _mm256_add_epi32(_mm256_and_si256(s1, q), _mm256_srli_epi32(s1, 31));

            _mm256_storeu_si256(dp, r0);
            _mm256_storeu_si256(dp.add(1), r1);

            dp = dp.add(2);
            sp = sp.add(2);
        }
        i += 4;
    }
    while i < n {
        dst[i].merge_from(&src[i]);
        src[i].s = [0; 4];
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri), not(target_feature = "avx2")))]
unsafe fn merge_and_zero_slice_sse2(dst: &mut [Bucket31], src: &mut [Bucket31]) {
    use core::arch::x86_64::*;
    let n = dst.len();
    // SAFETY: SSE2 is guaranteed on all x86_64 targets.
    // `#[allow(unused_unsafe)]` preserves MSRV 1.85 compatibility where these intrinsics were `unsafe fn`.
    #[allow(unused_unsafe)]
    let (q, zero) = unsafe { (_mm_set1_epi32(Q31 as i32), _mm_setzero_si128()) };
    let mut dp = dst.as_mut_ptr().cast::<__m128i>();
    let mut sp = src.as_mut_ptr().cast::<__m128i>();
    for _ in 0..n {
        // SAFETY: `Bucket31` is `#[repr(C, align(16))]`.
        unsafe {
            let b = _mm_load_si128(sp);
            _mm_store_si128(sp, zero);
            let a = _mm_load_si128(dp);
            let v = _mm_add_epi32(_mm_and_si128(b, q), _mm_srli_epi32(b, 31));
            let s = _mm_add_epi32(a, v);
            let r = _mm_add_epi32(_mm_and_si128(s, q), _mm_srli_epi32(s, 31));
            _mm_store_si128(dp, r);
            dp = dp.add(1);
            sp = sp.add(1);
        }
    }
}

/// Computes `[1, id, id^2, id^3]` in $\mathbb{F}_{2^{31}-1}$ for `clone()` (`+1`).
#[inline(always)]
pub fn clone_powers(id: u32) -> [u32; 4] {
    let p2 = mul_lazy(id, id);
    let p3 = mul_lazy(p2, id);
    [1, id, p2, p3]
}

/// Computes `[-1, -id, -id^2, -id^3]` in $\mathbb{F}_{2^{31}-1}$ for `drop()` (`-1`).
#[inline(always)]
pub fn drop_powers(id: u32) -> [u32; 4] {
    let p2 = mul_lazy(id, id);
    let p3 = mul_lazy(p2, id);
    [Q31 - 1, Q31 - id, Q31 - p2, Q31 - p3]
}

/// Computes `delta * [1, id, id^2, id^3]` in $\mathbb{F}_{2^{31}-1}$ for an arbitrary signed delta.
#[inline(always)]
pub fn signed_delta_powers(id: u32, delta: i64) -> [u32; 4] {
    let d = encode_signed(delta);
    let p2 = mul_mod(id, id);
    let p3 = mul_mod(p2, id);
    [d, mul_mod(d, id), mul_mod(d, p2), mul_mod(d, p3)]
}

/// Maps a 31-bit object ID to two guaranteed-distinct bipartite buckets in `[0, half)` and `[half, 2*half)`.
#[inline(always)]
pub const fn bipartite_hashes(id: u32, half_mask: usize, half: usize) -> (usize, usize) {
    let mut z = (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z ^= z >> 29;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let h1 = ((z >> 16) as usize) & half_mask;
    let h2 = half + (((z >> 40) as usize) & half_mask);
    (h1, h2)
}

/// Result of attempting closed-form Degree-1 / Degree-2 Hankel decoding on a single bucket.
#[derive(Debug, PartialEq, Eq)]
pub enum BucketDecode31 {
    /// Bucket has zero surviving entries.
    Empty,
    /// Exactly 1 surviving `(id, delta)` pair decoded and validated.
    One(u32, i64),
    /// Exactly 2 surviving `(id, delta)` pairs decoded and validated (including `delta1 + delta2 == 0`).
    Two((u32, i64), (u32, i64)),
    /// Bucket has degree >= 3 (will be peeled once neighbors are removed).
    Collision,
}

/// Closed-form Degree-1 & Degree-2 Berlekamp–Massey Hankel decoder for a single bucket.
pub fn decode_bucket<F>(b: &Bucket31, validate: F) -> BucketDecode31
where
    F: Fn(u32, i64) -> bool,
{
    let s0 = reduce_exact(b.s[0]);
    let s1 = reduce_exact(b.s[1]);
    let s2 = reduce_exact(b.s[2]);
    let s3 = reduce_exact(b.s[3]);

    if (s0 | s1 | s2 | s3) == 0 {
        return BucketDecode31::Empty;
    }

    let h2 = sub_mod(mul_mod(s0, s2), mul_mod(s1, s1));
    let h2_shift = sub_mod(mul_mod(s1, s3), mul_mod(s2, s2));

    // Degree-1 case: Hankel determinants vanish and S0 != 0.
    if h2 == 0 && h2_shift == 0 && s0 != 0 {
        let id = mul_mod(s1, inv_mod(s0));
        let delta = decode_signed(s0);
        if id != 0 && delta != 0 && validate(id, delta) {
            return BucketDecode31::One(id, delta);
        }
        return BucketDecode31::Collision;
    }

    // Degree-2 case: H2 != 0 (holds even when S0 == 0, i.e., opposite-sign zero-sum collisions!).
    if h2 == 0 {
        return BucketDecode31::Collision;
    }

    let inv_h2 = inv_mod(h2);
    let e1 = mul_mod(sub_mod(mul_mod(s0, s3), mul_mod(s1, s2)), inv_h2);
    let e2 = mul_mod(h2_shift, inv_h2);

    let four_e2 = add_mod(add_mod(e2, e2), add_mod(e2, e2));
    let disc = sub_mod(mul_mod(e1, e1), four_e2);

    let r = match sqrt_mod(disc) {
        Some(r) if r != 0 => r,
        _ => return BucketDecode31::Collision,
    };

    let p1 = mul_mod(add_mod(e1, r), INV2);
    let p2 = mul_mod(sub_mod(e1, r), INV2);
    if p1 == 0 || p2 == 0 || p1 == p2 {
        return BucketDecode31::Collision;
    }

    let d1_f = mul_mod(sub_mod(s1, mul_mod(p2, s0)), inv_mod(r));
    let d2_f = sub_mod(s0, d1_f);
    let d1 = decode_signed(d1_f);
    let d2 = decode_signed(d2_f);

    if d1 == 0 || d2 == 0 || !validate(p1, d1) || !validate(p2, d2) {
        return BucketDecode31::Collision;
    }

    let p1_sq = mul_mod(p1, p1);
    let p2_sq = mul_mod(p2, p2);
    let check_s2 = add_mod(mul_mod(d1_f, p1_sq), mul_mod(d2_f, p2_sq));
    let check_s3 = add_mod(
        mul_mod(d1_f, mul_mod(p1_sq, p1)),
        mul_mod(d2_f, mul_mod(p2_sq, p2)),
    );
    if check_s2 != s2 || check_s3 != s3 {
        return BucketDecode31::Collision;
    }

    BucketDecode31::Two((p1, d1), (p2, d2))
}

/// Peels a bipartite 2-hash Degree-2 Berlekamp–Massey table up to the random-graph 3-core
/// threshold ($1.675 B$ simultaneous survivors).
///
/// Returns `Ok(Vec<(id, delta)>)` if every bucket peels cleanly to zero, or `Err(remaining_buckets)`
/// if a non-empty 3-core remains.
pub fn peel_table<F>(buckets: &mut [Bucket31], oracle: F) -> Result<Vec<(u32, i64)>, usize>
where
    F: Fn(u32) -> bool,
{
    let mut queue = Vec::with_capacity(buckets.len() / 2);
    let mut in_queue = vec![false; buckets.len()];
    let mut recovered = Vec::new();
    peel_table_with_scratch(buckets, oracle, &mut queue, &mut in_queue, &mut recovered)?;
    Ok(recovered)
}

/// Zero-allocation version of [`peel_table`] that reuses caller-owned scratch buffers across epochs.
pub(crate) fn peel_table_with_scratch<F>(
    buckets: &mut [Bucket31],
    oracle: F,
    queue: &mut Vec<usize>,
    in_queue: &mut Vec<bool>,
    recovered: &mut Vec<(u32, i64)>,
) -> Result<usize, usize>
where
    F: Fn(u32) -> bool,
{
    let n = buckets.len();
    debug_assert!(n.is_power_of_two() && n >= 4);
    let half = n / 2;
    let half_mask = half - 1;

    queue.clear();
    if in_queue.len() != n {
        in_queue.resize(n, false);
    } else {
        in_queue.fill(false);
    }
    let start_len = recovered.len();

    for (i, b) in buckets.iter_mut().enumerate() {
        if !b.is_zero() {
            b.canonicalize();
            if !b.is_zero() {
                queue.push(i);
                in_queue[i] = true;
            }
        }
    }

    while let Some(idx) = queue.pop() {
        in_queue[idx] = false;
        if buckets[idx].is_zero() {
            continue;
        }
        let res = decode_bucket(&buckets[idx], |id, d| {
            if d == 0 || d.abs() >= (1i64 << 26) {
                return false;
            }
            let (h1, h2) = bipartite_hashes(id, half_mask, half);
            (h1 == idx || h2 == idx) && oracle(id)
        });

        match res {
            BucketDecode31::Empty | BucketDecode31::Collision => {}
            BucketDecode31::One(id, d) => {
                recovered.push((id, d));
                let (h1, h2) = bipartite_hashes(id, half_mask, half);
                buckets[h1].peel_item(id, d);
                buckets[h2].peel_item(id, d);
                for nb in [h1, h2] {
                    if !buckets[nb].is_zero() && !in_queue[nb] {
                        in_queue[nb] = true;
                        queue.push(nb);
                    }
                }
            }
            BucketDecode31::Two((id1, d1), (id2, d2)) => {
                recovered.push((id1, d1));
                recovered.push((id2, d2));
                for (id, d) in [(id1, d1), (id2, d2)] {
                    let (h1, h2) = bipartite_hashes(id, half_mask, half);
                    buckets[h1].peel_item(id, d);
                    buckets[h2].peel_item(id, d);
                    for nb in [h1, h2] {
                        if !buckets[nb].is_zero() && !in_queue[nb] {
                            in_queue[nb] = true;
                            queue.push(nb);
                        }
                    }
                }
            }
        }
    }

    let remaining = buckets.iter().filter(|b| !b.is_zero()).count();
    if remaining == 0 {
        Ok(recovered.len() - start_len)
    } else {
        Err(remaining)
    }
}

/// Exact full-column-rank $\mathbb{F}_{2^{31}-1}$ Gaussian elimination solver for rare
/// sub-threshold parallel triple edges (e.g. 3 IDs sharing the exact same `(h1, h2)` bucket pair)
/// or tiny `K_{3,3}` 3-cores left over after Degree-2 peeling.
///
/// # Mathematical Uniqueness Guarantee
/// Because `candidates` contains **every** live object ID whose `(h1, h2)` both lie in the
/// residual non-zero buckets, the true delta vector `d_true` is guaranteed to satisfy `A * d = b`.
/// We accept a solution **only** when Gaussian elimination establishes full column rank
/// (`rank == candidates.len()`, so `ker(A) = {0}` and `d` is algebraically unique) AND peeling
/// every recovered `(id, delta)` clears ALL residual buckets to exact zero!
#[cold]
#[inline(never)]
pub fn solve_residual_gauss(
    buckets: &mut [Bucket31],
    candidates: &[u32],
    recovered: &mut Vec<(u32, i64)>,
) -> Result<usize, usize> {
    let n = buckets.len();
    let half = n / 2;
    let half_mask = half - 1;
    let cols = candidates.len();

    let residual_idxs: Vec<usize> = buckets
        .iter()
        .enumerate()
        .filter_map(|(i, b)| if !b.is_zero() { Some(i) } else { None })
        .collect();
    let rem = residual_idxs.len();
    if rem == 0 {
        return Ok(0);
    }
    if cols == 0 || cols > 4 * rem || cols > 128 {
        return Err(rem);
    }

    // Build augmented matrix `[A | b]` of size `(4 * rem) x (cols + 1)` over F_{Q31}.
    let rows = 4 * rem;
    let stride = cols + 1;
    let mut mat = vec![0u32; rows * stride];

    // Map bucket index -> row group `0..rem`.
    let mut bucket_to_row = vec![usize::MAX; n];
    for (r_idx, &b_idx) in residual_idxs.iter().enumerate() {
        bucket_to_row[b_idx] = r_idx;
        let b = &buckets[b_idx];
        for k in 0..4 {
            mat[(r_idx * 4 + k) * stride + cols] = reduce_exact(b.s[k]);
        }
    }

    for (c_idx, &id) in candidates.iter().enumerate() {
        let (h1, h2) = bipartite_hashes(id, half_mask, half);
        let p2 = mul_mod(id, id);
        let p3 = mul_mod(p2, id);
        let pows = [1u32, id, p2, p3];
        for b_idx in [h1, h2] {
            let r_grp = bucket_to_row[b_idx];
            if r_grp != usize::MAX {
                for (k, &pk) in pows.iter().enumerate() {
                    let cell = &mut mat[(r_grp * 4 + k) * stride + c_idx];
                    *cell = add_mod(*cell, pk);
                }
            }
        }
    }

    // Gauss-Jordan elimination to Reduced Row Echelon Form (RREF) over F_{Q31}.
    let mut pivot_row = 0usize;
    for col in 0..cols {
        let mut found = None;
        for r in pivot_row..rows {
            if mat[r * stride + col] != 0 {
                found = Some(r);
                break;
            }
        }
        let Some(p_r) = found else {
            // Rank-deficient (non-trivial kernel) -> refuse to guess!
            return Err(rem);
        };
        if p_r != pivot_row {
            for c in col..stride {
                mat.swap(pivot_row * stride + c, p_r * stride + c);
            }
        }
        let inv_p = inv_mod(mat[pivot_row * stride + col]);
        for c in col..stride {
            mat[pivot_row * stride + c] = mul_mod(mat[pivot_row * stride + c], inv_p);
        }
        for r in 0..rows {
            if r == pivot_row {
                continue;
            }
            let factor = mat[r * stride + col];
            if factor != 0 {
                for c in col..stride {
                    let sub = mul_mod(factor, mat[pivot_row * stride + c]);
                    mat[r * stride + c] = sub_mod(mat[r * stride + c], sub);
                }
            }
        }
        pivot_row += 1;
    }

    // Verify all remaining `rows - cols` overdetermined equations reduced to `0 == 0`.
    for r in cols..rows {
        if mat[r * stride + cols] != 0 {
            return Err(rem);
        }
    }

    // Extract unique solution, validate signed delta bounds, and peel out of `buckets`.
    let mut solved: Vec<(u32, i64)> = Vec::new();
    for (c_idx, &id) in candidates.iter().enumerate() {
        let val = mat[c_idx * stride + cols];
        if val != 0 {
            let delta = decode_signed(val);
            if delta == 0 || delta.abs() >= (1i64 << 26) {
                return Err(rem);
            }
            solved.push((id, delta));
        }
    }

    for &(id, delta) in &solved {
        let (h1, h2) = bipartite_hashes(id, half_mask, half);
        buckets[h1].peel_item(id, delta);
        buckets[h2].peel_item(id, delta);
    }

    let still_remaining = buckets.iter().filter(|b| !b.is_zero()).count();
    if still_remaining == 0 {
        let added = solved.len();
        recovered.extend(solved);
        Ok(added)
    } else {
        Err(still_remaining)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_reduce_exact_sound() {
        let x: u32 = kani::any();
        let r = reduce_exact(x);
        assert!(r < Q31);
        let diff = (x as u64) - (r as u64);
        assert!(diff == 0 || diff == Q31 as u64 || diff == 2 * (Q31 as u64));
    }

    #[kani::proof]
    fn kani_add_lazy_sound() {
        let acc: u32 = kani::any();
        let v: u32 = kani::any();
        kani::assume(acc <= Q31 + 1);
        kani::assume(v <= Q31);
        let r = add_lazy(acc, v);
        assert!(r <= Q31 + 1);
        let sum = (acc as u64) + (v as u64);
        assert!(sum <= u32::MAX as u64);
        let diff = sum - (r as u64);
        assert!(diff == 0 || diff == Q31 as u64);
    }

    #[kani::proof]
    fn kani_fold_and_merge_lazy_sound() {
        let a: u32 = kani::any();
        let b: u32 = kani::any();
        kani::assume(a <= Q31 + 1);
        kani::assume(b <= Q31 + 1);
        let folded = (b & Q31) + (b >> 31);
        assert!(folded <= Q31);
        let r = add_lazy(a, folded);
        assert!(r <= Q31 + 1);
        let sum = (a as u64) + (b as u64);
        let diff = sum - (r as u64);
        assert!(diff == 0 || diff == Q31 as u64 || diff == 2 * (Q31 as u64));
    }

    #[kani::proof]
    fn kani_mersenne_product_fold_sound() {
        // Exact bit-level Mersenne fold used by `mul_lazy` and `mul_mod` over ALL reachable
        // 62-bit products `prod <= Q31 * Q31` (using shift-sub `(q << 31) - q == q * Q31`).
        let prod: u64 = kani::any();
        let max_prod = (Q31 as u64) * (Q31 as u64);
        kani::assume(prod <= max_prod);

        let lo = (prod as u32) & Q31;
        let hi = (prod >> 31) as u32;
        let s = lo + hi;
        let r_lazy = (s & Q31) + (s >> 31);
        assert!(r_lazy <= Q31);
        let q = (hi as u64) + ((s >> 31) as u64);
        assert_eq!(((q << 31) - q) + (r_lazy as u64), prod);

        let r_canon = if r_lazy >= Q31 { r_lazy - Q31 } else { r_lazy };
        assert!(r_canon < Q31);
        assert_eq!(r_canon, reduce_exact(r_lazy));
    }

    #[kani::proof]
    fn kani_add_sub_mod_canonical() {
        let a: u32 = kani::any();
        let b: u32 = kani::any();
        kani::assume(a < Q31);
        kani::assume(b < Q31);

        let sa = add_mod(a, b);
        assert!(sa < Q31);
        let sum = (a as u64) + (b as u64);
        let d_add = sum - (sa as u64);
        assert!(d_add == 0 || d_add == Q31 as u64);

        let sb = sub_mod(a, b);
        assert!(sb < Q31);
        assert_eq!(add_mod(sb, b), a);
    }

    #[kani::proof]
    fn kani_bucket_clone_drop_annihilate() {
        // For ALL symbolic lazy buckets `init[i] <= Q31 + 1` and ALL bounded power tuples
        // `p[i] <= Q31` (as guaranteed by `mul_lazy_bound`), adding `+p` and `Q31 - p` via
        // `Bucket31::add_powers_scalar` never overflows and annihilates exactly modulo `Q31`.
        let init = [
            kani::any::<u32>(),
            kani::any::<u32>(),
            kani::any::<u32>(),
            kani::any::<u32>(),
        ];
        let p = [
            kani::any::<u32>(),
            kani::any::<u32>(),
            kani::any::<u32>(),
            kani::any::<u32>(),
        ];
        let mut i = 0;
        while i < 4 {
            kani::assume(init[i] <= Q31 + 1);
            kani::assume(p[i] <= Q31);
            i += 1;
        }
        let neg_p = [Q31 - p[0], Q31 - p[1], Q31 - p[2], Q31 - p[3]];

        let mut base = Bucket31 { s: init };
        base.canonicalize();

        let mut b = Bucket31 { s: init };
        b.add_powers_scalar(p);
        assert!(b.s[0] <= Q31 + 1 && b.s[1] <= Q31 + 1 && b.s[2] <= Q31 + 1 && b.s[3] <= Q31 + 1);
        b.add_powers_scalar(neg_p);
        assert!(b.s[0] <= Q31 + 1 && b.s[1] <= Q31 + 1 && b.s[2] <= Q31 + 1 && b.s[3] <= Q31 + 1);
        b.canonicalize();
        assert_eq!(b, base);

        let mut zero_bucket = Bucket31::default();
        zero_bucket.add_powers_scalar(p);
        zero_bucket.add_powers_scalar(neg_p);
        zero_bucket.canonicalize();
        assert!(zero_bucket.is_zero());
    }

    #[kani::proof]
    fn kani_mul_lazy_boundary_inputs() {
        // Verify real `mul_lazy` / `mul_mod` / `clone_powers` / `drop_powers` with zero overflow
        // across symbolic small/large boundary IDs (`id` near 1 or `Q31 - 1`) without hitting SAT
        // 31x31 multiplier equivalence blowup (full `∀ a, b : Nat` congruence is proved in Lean 4).
        let id: u32 = kani::any();
        let near_low = id >= 1 && id <= 1024;
        let near_high = id >= Q31 - 1024 && id < Q31;
        kani::assume(near_low || near_high);

        let cp = clone_powers(id);
        let dp = drop_powers(id);
        let mut i = 0;
        while i < 4 {
            assert!(cp[i] <= Q31);
            assert!(dp[i] <= Q31);
            assert_eq!(reduce_exact(add_lazy(cp[i], dp[i])), 0);
            i += 1;
        }
    }

    #[kani::proof]
    fn kani_signed_encode_decode_roundtrip() {
        let half = (Q31 / 2) as i64;
        let v: i64 = kani::any();
        kani::assume(v >= -half && v <= half);
        let enc = encode_signed(v);
        assert!(enc < Q31);
        assert_eq!(decode_signed(enc), v);
        assert_eq!(add_mod(enc, encode_signed(-v)), 0);
    }

    #[kani::proof]
    fn kani_bipartite_hashes_disjoint() {
        let id: u32 = kani::any();
        let (h1, h2) = bipartite_hashes(id, 1023, 1024);
        assert!(h1 < 1024);
        assert!(h2 >= 1024 && h2 < 2048);
        assert_ne!(h1, h2);
    }
}
