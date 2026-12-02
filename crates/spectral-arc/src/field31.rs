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
            let r = vsraq_n_u32(vandq_u32(s, q), s, 31);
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

    /// Merges another bucket into `self` modulo $Q_{31}$.
    #[inline(always)]
    pub fn merge_from(&mut self, other: &Self) {
        // Canonicalize `other` elements lazily if needed (`<= Q31 + 1` -> `<= Q31`) before adding.
        let v = [
            reduce_exact(other.s[0]),
            reduce_exact(other.s[1]),
            reduce_exact(other.s[2]),
            reduce_exact(other.s[3]),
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
    let n = buckets.len();
    debug_assert!(n.is_power_of_two() && n >= 4);
    let half = n / 2;
    let half_mask = half - 1;

    let mut queue: Vec<usize> = Vec::with_capacity(n / 2);
    let mut in_queue = vec![false; n];

    for (i, b) in buckets.iter_mut().enumerate() {
        if !b.is_zero() {
            b.canonicalize();
            if !b.is_zero() {
                queue.push(i);
                in_queue[i] = true;
            }
        }
    }

    let mut recovered: Vec<(u32, i64)> = Vec::new();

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
        Ok(recovered)
    } else {
        Err(remaining)
    }
}
