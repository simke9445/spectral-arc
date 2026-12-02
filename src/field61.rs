//! Mersenne prime field F_{2^61 - 1} with branchless lazy fold, ARM64 NEON bucket
//! updates, 59-squaring closed-form square roots, and exact Degree-1 / Degree-2
//! Berlekamp-Massey Hankel decoding.

pub const Q61: u64 = (1u64 << 61) - 1; // 2^61 - 1 = 2305843009213693951 (prime, === 3 mod 4)
pub const INV2: u64 = 1u64 << 60;      // 2^{-1} mod (2^61 - 1)

#[inline(always)]
pub fn reduce_exact(x: u64) -> u64 {
    let r = (x & Q61) + (x >> 61);
    if r >= Q61 { r - Q61 } else { r }
}

#[inline(always)]
pub fn add_mod(a: u64, b: u64) -> u64 {
    let s = a + b;
    let r = (s & Q61) + (s >> 61);
    if r >= Q61 { r - Q61 } else { r }
}

#[inline(always)]
pub fn sub_mod(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { Q61 - (b - a) }
}

#[inline(always)]
pub fn neg_mod(a: u64) -> u64 {
    if a == 0 { 0 } else { Q61 - a }
}

#[inline(always)]
pub fn mul_mod(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = (prod as u64) & Q61;
    let hi = (prod >> 61) as u64;
    let s = lo + hi;
    let r = (s & Q61) + (s >> 61);
    if r >= Q61 { r - Q61 } else { r }
}

/// Branchless multiplication for hot path when b < 2^54 and a <= Q61.
/// Output is mathematically guaranteed <= Q61 (never Q61 + 1).
#[inline(always)]
pub fn mul_lazy_small(a: u64, b: u64) -> u64 {
    debug_assert!(a <= Q61 && b < (1u64 << 54));
    let prod = (a as u128) * (b as u128);
    let lo = (prod as u64) & Q61;
    let hi = (prod >> 61) as u64;
    let s = lo + hi;
    (s & Q61) + (s >> 61)
}

/// Branchless lazy addition maintaining invariant acc <= Q61 + 1 for v <= Q61.
#[inline(always)]
pub fn add_lazy(acc: u64, v: u64) -> u64 {
    let s = acc + v;
    (s & Q61) + (s >> 61)
}

pub fn pow_mod(mut base: u64, mut exp: u64) -> u64 {
    let mut res = 1u64;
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
pub fn inv_mod(a: u64) -> u64 {
    debug_assert!(a != 0 && a < Q61);
    pow_mod(a, Q61 - 2)
}

/// Closed-form square root in F_{2^61 - 1}:
/// Since q = 2^61 - 1 === 3 (mod 4), (q + 1) / 4 = 2^59, so sqrt(d) = d^(2^59) —
/// literally 59 squarings with zero extra multiplications!
#[inline]
pub fn sqrt_mod(d: u64) -> Option<u64> {
    let d = reduce_exact(d);
    if d == 0 {
        return Some(0);
    }
    let mut r = d;
    for _ in 0..59 {
        r = mul_mod(r, r);
    }
    if mul_mod(r, r) == d {
        Some(r)
    } else {
        None
    }
}

#[inline(always)]
pub fn decode_signed(v: u64) -> i64 {
    let v = reduce_exact(v);
    if v <= Q61 / 2 {
        v as i64
    } else {
        -((Q61 - v) as i64)
    }
}

#[inline(always)]
pub fn encode_signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) % Q61
    } else {
        let abs = v.unsigned_abs() % Q61;
        if abs == 0 { 0 } else { Q61 - abs }
    }
}

/// A 32-byte (half-cache-line) bucket storing 4 Newton power sums (S0, S1, S2, S3) in F_{2^61 - 1}.
#[repr(C, align(32))]
#[derive(Clone, Copy, Default, Debug)]
pub struct Bucket {
    pub s: [u64; 4],
}

impl Bucket {
    #[inline(always)]
    pub fn add_powers(&mut self, vals: [u64; 4]) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let q = vdupq_n_u64(Q61);
            let a01 = vld1q_u64(self.s.as_ptr());
            let v01 = vld1q_u64(vals.as_ptr());
            let s01 = vaddq_u64(a01, v01);
            let r01 = vsraq_n_u64(vandq_u64(s01, q), s01, 61);
            vst1q_u64(self.s.as_mut_ptr(), r01);

            let a23 = vld1q_u64(self.s.as_ptr().add(2));
            let v23 = vld1q_u64(vals.as_ptr().add(2));
            let s23 = vaddq_u64(a23, v23);
            let r23 = vsraq_n_u64(vandq_u64(s23, q), s23, 61);
            vst1q_u64(self.s.as_mut_ptr().add(2), r23);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.s[0] = add_lazy(self.s[0], vals[0]);
            self.s[1] = add_lazy(self.s[1], vals[1]);
            self.s[2] = add_lazy(self.s[2], vals[2]);
            self.s[3] = add_lazy(self.s[3], vals[3]);
        }
    }

    #[inline(always)]
    pub fn merge_from(&mut self, other: &Bucket) {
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
        self.s[0] == 0 && self.s[1] == 0 && self.s[2] == 0 && self.s[3] == 0
    }

    /// Subtract delta * (1, p, p^2, p^3) from a canonicalized bucket (used during peeling).
    #[inline]
    pub fn peel_item(&mut self, p: u64, delta: i64) {
        let neg_d = encode_signed(-delta);
        let p2 = mul_mod(p, p);
        let p3 = mul_mod(p2, p);
        self.s[0] = add_mod(self.s[0], neg_d);
        self.s[1] = add_mod(self.s[1], mul_mod(neg_d, p));
        self.s[2] = add_mod(self.s[2], mul_mod(neg_d, p2));
        self.s[3] = add_mod(self.s[3], mul_mod(neg_d, p3));
    }
}

/// Compute [1, p, p^2, p^3] for `clone` (+1) or [Q-1, Q-p, Q-p^2, Q-p^3] for `drop` (-1).
#[inline(always)]
pub fn clone_powers(p: u64) -> [u64; 4] {
    let p2 = mul_lazy_small(p, p);
    let p3 = mul_lazy_small(p2, p);
    [1, p, p2, p3]
}

#[inline(always)]
pub fn drop_powers(p: u64) -> [u64; 4] {
    let p2 = mul_lazy_small(p, p);
    let p3 = mul_lazy_small(p2, p);
    [Q61 - 1, Q61 - p, Q61 - p2, Q61 - p3]
}

#[inline(always)]
pub fn signed_delta_powers(p: u64, delta: i64) -> [u64; 4] {
    let d = encode_signed(delta);
    let p2 = mul_mod(p, p);
    let p3 = mul_mod(p2, p);
    [d, mul_mod(d, p), mul_mod(d, p2), mul_mod(d, p3)]
}

#[derive(Debug, PartialEq, Eq)]
pub enum BucketDecode {
    Empty,
    One(u64, i64),
    Two((u64, i64), (u64, i64)),
    Collision, // degree >= 3
}

/// Exact Degree-1 & Degree-2 Berlekamp-Massey Hankel decoder for a single bucket.
/// `validate` checks that a recovered (p_key, delta) is a plausible live pointer belonging to this bucket.
pub fn decode_bucket<F>(b: &Bucket, validate: F) -> BucketDecode
where
    F: Fn(u64, i64) -> bool,
{
    let s0 = reduce_exact(b.s[0]);
    let s1 = reduce_exact(b.s[1]);
    let s2 = reduce_exact(b.s[2]);
    let s3 = reduce_exact(b.s[3]);

    if s0 == 0 && s1 == 0 && s2 == 0 && s3 == 0 {
        return BucketDecode::Empty;
    }

    // 2x2 Hankel determinant: H2 = S0*S2 - S1^2
    let h2 = sub_mod(mul_mod(s0, s2), mul_mod(s1, s1));
    // Shifted Hankel determinant: H2' = S1*S3 - S2^2
    let h2_shift = sub_mod(mul_mod(s1, s3), mul_mod(s2, s2));

    // Case 1: Single survivor (H2 == 0 and H2' == 0 and S0 != 0)
    if h2 == 0 && h2_shift == 0 && s0 != 0 {
        let p = mul_mod(s1, inv_mod(s0));
        let delta = decode_signed(s0);
        if p != 0 && delta != 0 && validate(p, delta) {
            return BucketDecode::One(p, delta);
        }
        return BucketDecode::Collision;
    }

    // Case 2: Two survivors (H2 != 0 — works even when S0 == 0, i.e., delta1 + delta2 == 0!)
    if h2 == 0 {
        return BucketDecode::Collision;
    }

    let inv_h2 = inv_mod(h2);
    // e1 = p1 + p2 = (S0*S3 - S1*S2) / H2
    let num_e1 = sub_mod(mul_mod(s0, s3), mul_mod(s1, s2));
    let e1 = mul_mod(num_e1, inv_h2);
    // e2 = p1 * p2 = (S1*S3 - S2^2) / H2 = H2' / H2
    let e2 = mul_mod(h2_shift, inv_h2);

    // Solve x^2 - e1*x + e2 = 0 => disc = e1^2 - 4*e2
    let four_e2 = add_mod(add_mod(e2, e2), add_mod(e2, e2));
    let disc = sub_mod(mul_mod(e1, e1), four_e2);

    let r = match sqrt_mod(disc) {
        Some(r) if r != 0 => r,
        _ => return BucketDecode::Collision,
    };

    let p1 = mul_mod(add_mod(e1, r), INV2);
    let p2 = mul_mod(sub_mod(e1, r), INV2);
    if p1 == 0 || p2 == 0 || p1 == p2 {
        return BucketDecode::Collision;
    }

    // Vandermonde solve: delta1 = (S1 - p2*S0) / (p1 - p2) = (S1 - p2*S0) / r
    let d1_f = mul_mod(sub_mod(s1, mul_mod(p2, s0)), inv_mod(r));
    let d2_f = sub_mod(s0, d1_f);
    let d1 = decode_signed(d1_f);
    let d2 = decode_signed(d2_f);

    if d1 == 0 || d2 == 0 {
        return BucketDecode::Collision;
    }

    if !validate(p1, d1) || !validate(p2, d2) {
        return BucketDecode::Collision;
    }

    // Algebraic double-check against S2 and S3
    let p1_sq = mul_mod(p1, p1);
    let p2_sq = mul_mod(p2, p2);
    let check_s2 = add_mod(mul_mod(d1_f, p1_sq), mul_mod(d2_f, p2_sq));
    let check_s3 = add_mod(
        mul_mod(d1_f, mul_mod(p1_sq, p1)),
        mul_mod(d2_f, mul_mod(p2_sq, p2)),
    );
    if check_s2 != s2 || check_s3 != s3 {
        return BucketDecode::Collision;
    }

    BucketDecode::Two((p1, d1), (p2, d2))
}

/// Fast bipartite 2-hash mapping a pointer key `p` to two guaranteed-distinct buckets
/// in `[0, half)` and `[half, 2*half)`.
#[inline(always)]
pub fn bipartite_hashes(p: u64, half_mask: usize, half: usize) -> (usize, usize) {
    // SplitMix-style bijective avalanche mixing (2 multiplies, zero branches)
    let mut z = p.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z ^= z >> 30;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 27;
    let h1 = (z as usize) & half_mask;
    let h2 = half + (((z >> 32) as usize) & half_mask);
    (h1, h2)
}

/// Peeling decoder for a bipartite 2-hash Degree-2 Berlekamp-Massey table of size `B = 2 * half`.
/// Achieves the random-graph 3-core capacity threshold of ~1.675 * B simultaneous survivors!
pub fn peel_table<F>(
    buckets: &mut [Bucket],
    oracle: F,
) -> Result<Vec<(u64, i64)>, usize>
where
    F: Fn(u64) -> bool,
{
    let n = buckets.len();
    debug_assert!(n.is_power_of_two() && n >= 4);
    let half = n / 2;
    let half_mask = half - 1;

    for b in buckets.iter_mut() {
        b.canonicalize();
    }

    let mut recovered: Vec<(u64, i64)> = Vec::new();
    let mut queue: Vec<usize> = (0..n).filter(|&i| !buckets[i].is_zero()).collect();
    let mut in_queue = vec![false; n];
    for &idx in &queue {
        in_queue[idx] = true;
    }

    while let Some(idx) = queue.pop() {
        in_queue[idx] = false;
        if buckets[idx].is_zero() {
            continue;
        }
        let res = decode_bucket(&buckets[idx], |p, d| {
            if d == 0 || d.abs() >= (1i64 << 32) {
                return false;
            }
            let (h1, h2) = bipartite_hashes(p, half_mask, half);
            (h1 == idx || h2 == idx) && oracle(p)
        });

        match res {
            BucketDecode::Empty => {}
            BucketDecode::One(p, d) => {
                recovered.push((p, d));
                let (h1, h2) = bipartite_hashes(p, half_mask, half);
                buckets[h1].peel_item(p, d);
                buckets[h2].peel_item(p, d);
                for nb in [h1, h2] {
                    if !buckets[nb].is_zero() && !in_queue[nb] {
                        in_queue[nb] = true;
                        queue.push(nb);
                    }
                }
            }
            BucketDecode::Two((p1, d1), (p2, d2)) => {
                recovered.push((p1, d1));
                recovered.push((p2, d2));
                for (p, d) in [(p1, d1), (p2, d2)] {
                    let (h1, h2) = bipartite_hashes(p, half_mask, half);
                    buckets[h1].peel_item(p, d);
                    buckets[h2].peel_item(p, d);
                    for nb in [h1, h2] {
                        if !buckets[nb].is_zero() && !in_queue[nb] {
                            in_queue[nb] = true;
                            queue.push(nb);
                        }
                    }
                }
            }
            BucketDecode::Collision => {}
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
    fn test_sqrt_and_zero_sum_degree2() {
        // Test opposite-sign zero-sum collision (delta1 = +1, delta2 = -1)
        // AND page-aligned pointers differing by 16384!
        let p1 = 0x0000_6000_0100_0000u64 >> 3;
        let p2 = (0x0000_6000_0100_0000u64 + 16384) >> 3;
        let mut b = Bucket::default();
        b.add_powers(clone_powers(p1));
        b.add_powers(drop_powers(p2));
        b.canonicalize();
        assert_eq!(b.s[0], 0, "S0 must be 0 for opposite-sign collision");
        let dec = decode_bucket(&b, |_, _| true);
        match dec {
            BucketDecode::Two((a, da), (c, dc)) => {
                let mut got = vec![(a, da), (c, dc)];
                got.sort_unstable();
                let mut exp = vec![(p1, 1), (p2, -1)];
                exp.sort_unstable();
                assert_eq!(got, exp);
            }
            other => panic!("expected Two, got {:?}", other),
        }
    }

    #[test]
    fn test_3core_capacity_over_150_percent() {
        // Verify we can decode 1.50 * B simultaneous surviving pointers!
        // (Standard 3-hash IBLT caps at ~0.81 * B; 2-hash IBLT caps at ~0.50 * B!)
        const B: usize = 512;
        const N: usize = 768; // 1.50 * B!
        let half = B / 2;
        let half_mask = half - 1;

        let mut buckets = vec![Bucket::default(); B];
        let mut expected = Vec::with_capacity(N);
        let mut live_set = HashSet::with_capacity(N);

        for i in 0..N {
            let ptr = (0x0000_6000_0000_1000u64 + (i as u64) * 64) >> 3;
            let delta = if i % 2 == 0 { (i as i64 % 7) + 1 } else { -((i as i64 % 7) + 1) };
            expected.push((ptr, delta));
            live_set.insert(ptr);
            let (h1, h2) = bipartite_hashes(ptr, half_mask, half);
            let pw = signed_delta_powers(ptr, delta);
            buckets[h1].add_powers(pw);
            buckets[h2].add_powers(pw);
        }

        // Also inject 10,000 transient clone/drop pairs that must annihilate completely!
        for t in 0..10_000u64 {
            let tp = (0x0000_7000_0000_0000u64 + t * 16) >> 3;
            let (h1, h2) = bipartite_hashes(tp, half_mask, half);
            let cp = clone_powers(tp);
            let dp = drop_powers(tp);
            buckets[h1].add_powers(cp);
            buckets[h2].add_powers(cp);
            buckets[h1].add_powers(dp);
            buckets[h2].add_powers(dp);
        }

        let mut decoded = peel_table(&mut buckets, |p| live_set.contains(&p))
            .expect("1.50x B must decode completely below 1.675x 3-core threshold");
        decoded.sort_unstable();
        expected.sort_unstable();
        assert_eq!(decoded, expected);
    }
}
