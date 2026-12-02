//! Mersenne prime field F_{2^31 - 1} with:
//! - 16-byte buckets (`[u32; 4]`) fitting in ONE SINGLE 128-bit ARM64 NEON register
//! - 3-instruction branchless NEON Mersenne fold (`vaddq_u32` + `vandq_u32` + `vsraq_n_u32`)
//! - Native 64-bit multiplication (zero u128 / UMULH)
//! - Closed-form 29-squaring square root: sqrt(d) = d^(2^29) mod (2^31 - 1)
//! - Exact Degree-1 / Degree-2 Berlekamp-Massey Hankel peeling (3-core cap = 1.675 * B)

pub const Q31: u32 = (1u32 << 31) - 1; // 2^31 - 1 = 2147483647 (prime, === 3 mod 4)
pub const INV2: u32 = 1u32 << 30;      // 2^{-1} mod (2^31 - 1)

#[inline(always)]
pub fn reduce_exact(x: u32) -> u32 {
    let r = (x & Q31) + (x >> 31);
    if r >= Q31 { r - Q31 } else { r }
}

#[inline(always)]
pub fn add_mod(a: u32, b: u32) -> u32 {
    let s = a + b;
    let r = (s & Q31) + (s >> 31);
    if r >= Q31 { r - Q31 } else { r }
}

#[inline(always)]
pub fn sub_mod(a: u32, b: u32) -> u32 {
    if a >= b { a - b } else { Q31 - (b - a) }
}

#[inline(always)]
pub fn mul_mod(a: u32, b: u32) -> u32 {
    let prod = (a as u64) * (b as u64);
    let lo = (prod as u32) & Q31;
    let hi = (prod >> 31) as u32;
    let s = lo + hi;
    let r = (s & Q31) + (s >> 31);
    if r >= Q31 { r - Q31 } else { r }
}

/// Branchless hot-path multiplication in F_{2^31 - 1} using native 64-bit MUL.
/// For ALL a, b <= Q31, output is mathematically guaranteed <= Q31 (never Q31 + 1).
#[inline(always)]
pub fn mul_lazy(a: u32, b: u32) -> u32 {
    debug_assert!(a <= Q31 && b <= Q31);
    let prod = (a as u64) * (b as u64);
    let lo = (prod as u32) & Q31;
    let hi = (prod >> 31) as u32;
    let s = lo + hi;
    (s & Q31) + (s >> 31)
}

#[inline(always)]
pub fn add_lazy(acc: u32, v: u32) -> u32 {
    let s = acc + v;
    (s & Q31) + (s >> 31)
}

pub fn pow_mod(mut base: u32, mut exp: u32) -> u32 {
    let mut res = 1u32;
    base = reduce_exact(base);
    while exp > 0 {
        if exp & 1 == 1 {
            res = mul_mod(res, base);
        }
        base = mul_mod(base, base);
        exp >>= 1;
    }
    res
}

#[inline]
pub fn inv_mod(a: u32) -> u32 {
    debug_assert!(a != 0 && a < Q31);
    pow_mod(a, Q31 - 2)
}

/// Closed-form square root in F_{2^31 - 1}:
/// Since q = 2^31 - 1 === 3 (mod 4), (q + 1) / 4 = 2^29 => literally 29 squarings!
#[inline]
pub fn sqrt_mod(d: u32) -> Option<u32> {
    let d = reduce_exact(d);
    if d == 0 {
        return Some(0);
    }
    let mut r = d;
    for _ in 0..29 {
        r = mul_mod(r, r);
    }
    if mul_mod(r, r) == d {
        Some(r)
    } else {
        None
    }
}

#[inline(always)]
pub fn decode_signed(v: u32) -> i64 {
    let v = reduce_exact(v);
    if v <= Q31 / 2 {
        v as i64
    } else {
        -((Q31 - v) as i64)
    }
}

#[inline(always)]
pub fn encode_signed(v: i64) -> u32 {
    let q = Q31 as u64;
    if v >= 0 {
        ((v as u64) % q) as u32
    } else {
        let abs = (v.unsigned_abs() % q) as u32;
        if abs == 0 { 0 } else { Q31 - abs }
    }
}

/// 16-byte bucket storing [S0, S1, S2, S3] in F_{2^31 - 1}: fits in ONE 128-bit NEON register!
#[repr(C, align(16))]
#[derive(Clone, Copy, Default, Debug)]
pub struct Bucket31 {
    pub s: [u32; 4],
}

impl Bucket31 {
    #[inline(always)]
    pub fn add_powers(&mut self, vals: [u32; 4]) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let q = vdupq_n_u32(Q31);
            let a = vld1q_u32(self.s.as_ptr());
            let v = vld1q_u32(vals.as_ptr());
            let s = vaddq_u32(a, v);
            let r = vsraq_n_u32(vandq_u32(s, q), s, 31);
            vst1q_u32(self.s.as_mut_ptr(), r);
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::*;
            let q = _mm_set1_epi32(Q31 as i32);
            let a = _mm_load_si128(self.s.as_ptr() as *const __m128i);
            let v = _mm_loadu_si128(vals.as_ptr() as *const __m128i);
            let s = _mm_add_epi32(a, v);
            let r = _mm_add_epi32(_mm_and_si128(s, q), _mm_srli_epi32(s, 31));
            _mm_store_si128(self.s.as_mut_ptr() as *mut __m128i, r);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            self.s[0] = add_lazy(self.s[0], vals[0]);
            self.s[1] = add_lazy(self.s[1], vals[1]);
            self.s[2] = add_lazy(self.s[2], vals[2]);
            self.s[3] = add_lazy(self.s[3], vals[3]);
        }
    }

    #[inline(always)]
    pub fn merge_from(&mut self, other: &Bucket31) {
        self.add_powers(other.s);
    }

    #[inline(always)]
    pub fn canonicalize(&mut self) {
        self.s[0] = reduce_exact(self.s[0]);
        self.s[1] = reduce_exact(self.s[1]);
        self.s[2] = reduce_exact(self.s[2]);
        self.s[3] = reduce_exact(self.s[3]);
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        (self.s[0] | self.s[1] | self.s[2] | self.s[3]) == 0
    }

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

#[inline(always)]
pub fn clone_powers(id: u32) -> [u32; 4] {
    let p2 = mul_lazy(id, id);
    let p3 = mul_lazy(p2, id);
    [1, id, p2, p3]
}

#[inline(always)]
pub fn drop_powers(id: u32) -> [u32; 4] {
    let p2 = mul_lazy(id, id);
    let p3 = mul_lazy(p2, id);
    [Q31 - 1, Q31 - id, Q31 - p2, Q31 - p3]
}

#[inline(always)]
pub fn signed_delta_powers(id: u32, delta: i64) -> [u32; 4] {
    let d = encode_signed(delta);
    let p2 = mul_mod(id, id);
    let p3 = mul_mod(p2, id);
    [d, mul_mod(d, id), mul_mod(d, p2), mul_mod(d, p3)]
}

/// Fast bipartite 2-hash mapping a 31-bit object ID to two guaranteed-distinct buckets
/// in `[0, half)` and `[half, 2*half)`.
#[inline(always)]
pub fn bipartite_hashes(id: u32, half_mask: usize, half: usize) -> (usize, usize) {
    // 1 single 64-bit multiply avalanche (Murmur/SplitMix style) -> 2 independent halves!
    let mut z = (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z ^= z >> 29;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let h1 = ((z >> 16) as usize) & half_mask;
    let h2 = half + (((z >> 40) as usize) & half_mask);
    (h1, h2)
}

#[derive(Debug, PartialEq, Eq)]
pub enum BucketDecode31 {
    Empty,
    One(u32, i64),
    Two((u32, i64), (u32, i64)),
    Collision,
}

/// Exact Degree-1 & Degree-2 Berlekamp-Massey Hankel decoder in F_{2^31 - 1}.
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

    if h2 == 0 && h2_shift == 0 && s0 != 0 {
        let p = mul_mod(s1, inv_mod(s0));
        let delta = decode_signed(s0);
        if p != 0 && delta != 0 && validate(p, delta) {
            return BucketDecode31::One(p, delta);
        }
        return BucketDecode31::Collision;
    }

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

    if d1 == 0 || d2 == 0 {
        return BucketDecode31::Collision;
    }
    if !validate(p1, d1) || !validate(p2, d2) {
        return BucketDecode31::Collision;
    }

    // Algebraic consistency check against S2 & S3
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

/// Peeling decoder for a bipartite 2-hash Degree-2 Berlekamp-Massey table over F_{2^31 - 1}.
pub fn peel_table<F>(
    buckets: &mut [Bucket31],
    oracle: F,
) -> Result<Vec<(u32, i64)>, usize>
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
            // Plausible single-epoch delta (< 67M) + exact bucket membership + live slab oracle
            if d == 0 || d.abs() >= (1i64 << 26) {
                return false;
            }
            let (h1, h2) = bipartite_hashes(id, half_mask, half);
            (h1 == idx || h2 == idx) && oracle(id)
        });

        match res {
            BucketDecode31::Empty => {}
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
            BucketDecode31::Collision => {}
        }
    }

    let remaining = buckets.iter().filter(|b| !b.is_zero()).count();
    if remaining == 0 {
        Ok(recovered)
    } else {
        Err(remaining)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_f31_zero_sum_degree2_and_3core_155pct() {
        // Test opposite-sign zero-sum collision in F_{2^31 - 1}
        let mut b = Bucket31::default();
        b.add_powers(clone_powers(42));
        b.add_powers(drop_powers(100_007));
        b.canonicalize();
        assert_eq!(b.s[0], 0);
        match decode_bucket(&b, |_, _| true) {
            BucketDecode31::Two(a, c) => {
                let mut got = vec![a, c];
                got.sort_unstable();
                assert_eq!(got, vec![(42, 1), (100_007, -1)]);
            }
            other => panic!("expected Two, got {:?}", other),
        }

        // Test 1.55x B simultaneous survivors in B = 2048 (3,174 survivors in 32 KB!)
        const B: usize = 2048;
        const N: usize = 3174; // 1.55 * B
        let half = B / 2;
        let half_mask = half - 1;
        let mut buckets = vec![Bucket31::default(); B];
        let mut live = HashSet::with_capacity(N);
        let mut expected = Vec::with_capacity(N);

        for i in 0..N {
            let id = (i as u32) + 1;
            let delta = if i % 2 == 0 { (i as i64 % 9) + 1 } else { -((i as i64 % 9) + 1) };
            live.insert(id);
            expected.push((id, delta));
            let (h1, h2) = bipartite_hashes(id, half_mask, half);
            let pw = signed_delta_powers(id, delta);
            buckets[h1].add_powers(pw);
            buckets[h2].add_powers(pw);
        }
        // Inject 50,000 transient pairs that must annihilate
        for t in 1..=50_000u32 {
            let id = 1_000_000 + t;
            let (h1, h2) = bipartite_hashes(id, half_mask, half);
            let cp = clone_powers(id);
            let dp = drop_powers(id);
            buckets[h1].add_powers(cp);
            buckets[h2].add_powers(cp);
            buckets[h1].add_powers(dp);
            buckets[h2].add_powers(dp);
        }

        let mut decoded = peel_table(&mut buckets, |id| live.contains(&id))
            .expect("1.55x B must peel cleanly in F_{2^31-1}");
        decoded.sort_unstable();
        expected.sort_unstable();
        assert_eq!(decoded, expected);
    }
}
