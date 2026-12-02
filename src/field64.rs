//! Prime field F_q with q = 2^64 - 59, plus Berlekamp-Massey, Cantor-Zassenhaus,
//! and Forney's formula — implementing the Checkpoint v1 algebraic decoder.

pub const Q64: u64 = u64::MAX - 58; // 2^64 - 59 = 18446744073709551557 (prime)
const Q64_U128: u128 = Q64 as u128;

#[inline(always)]
pub fn add_mod(a: u64, b: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    if s >= Q64_U128 {
        (s - Q64_U128) as u64
    } else {
        s as u64
    }
}

#[inline(always)]
pub fn sub_mod(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        Q64 - (b - a)
    }
}

#[inline(always)]
pub fn neg_mod(a: u64) -> u64 {
    if a == 0 { 0 } else { Q64 - a }
}

#[inline(always)]
pub fn mul_mod(a: u64, b: u64) -> u64 {
    // 2^64 === 59 (mod Q64)
    let prod = (a as u128) * (b as u128);
    let lo = prod as u64 as u128;
    let hi = prod >> 64;
    let t = lo + hi * 59;
    let t2 = (t as u64 as u128) + (t >> 64) * 59;
    if t2 >= Q64_U128 {
        (t2 - Q64_U128) as u64
    } else {
        t2 as u64
    }
}

pub fn pow_mod(mut base: u64, mut exp: u64) -> u64 {
    let mut res = 1u64;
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
    debug_assert!(a != 0 && a < Q64);
    pow_mod(a, Q64 - 2)
}

#[inline]
pub fn decode_signed(v: u64) -> i64 {
    if v <= Q64 / 2 {
        v as i64
    } else {
        -((Q64 - v) as i64)
    }
}

#[inline]
pub fn encode_signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) % Q64
    } else {
        let abs = v.unsigned_abs() % Q64;
        if abs == 0 { 0 } else { Q64 - abs }
    }
}

// --- Polynomial arithmetic over F_{Q64}[x] ---
// Polynomials are represented as Vec<u64> with p[i] = coeff of x^i, trimmed so top != 0.

fn poly_trim(p: &mut Vec<u64>) {
    while p.last() == Some(&0) {
        p.pop();
    }
}

fn poly_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let mut r = vec![0u64; a.len() + b.len() - 1];
    for (i, &av) in a.iter().enumerate() {
        if av == 0 { continue; }
        for (j, &bv) in b.iter().enumerate() {
            if bv == 0 { continue; }
            r[i + j] = add_mod(r[i + j], mul_mod(av, bv));
        }
    }
    poly_trim(&mut r);
    r
}

fn poly_divmod(a: &[u64], b: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let mut rem = a.to_vec();
    poly_trim(&mut rem);
    let mut b_len = b.len();
    while b_len > 0 && b[b_len - 1] == 0 {
        b_len -= 1;
    }
    assert!(b_len > 0, "polynomial division by zero");
    if rem.len() < b_len {
        return (vec![], rem);
    }
    let inv_lead = inv_mod(b[b_len - 1]);
    let mut q = vec![0u64; rem.len() - b_len + 1];
    for i in (b_len - 1..rem.len()).rev() {
        let c = rem[i];
        if c == 0 { continue; }
        let factor = mul_mod(c, inv_lead);
        let shift = i - (b_len - 1);
        q[shift] = factor;
        for j in 0..b_len {
            rem[shift + j] = sub_mod(rem[shift + j], mul_mod(factor, b[j]));
        }
    }
    poly_trim(&mut q);
    poly_trim(&mut rem);
    (q, rem)
}

fn poly_rem(a: &[u64], b: &[u64]) -> Vec<u64> {
    poly_divmod(a, b).1
}

fn poly_gcd(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut x = a.to_vec();
    let mut y = b.to_vec();
    poly_trim(&mut x);
    poly_trim(&mut y);
    while !y.is_empty() {
        let r = poly_rem(&x, &y);
        x = y;
        y = r;
    }
    if let Some(&lead) = x.last() {
        let inv = inv_mod(lead);
        for c in &mut x {
            *c = mul_mod(*c, inv);
        }
    }
    x
}

fn poly_pow_mod(base: &[u64], mut exp: u64, modulus: &[u64]) -> Vec<u64> {
    let mut res = vec![1u64];
    let mut b = poly_rem(base, modulus);
    while exp > 0 {
        if exp & 1 == 1 {
            res = poly_rem(&poly_mul(&res, &b), modulus);
        }
        b = poly_rem(&poly_mul(&b, &b), modulus);
        exp >>= 1;
    }
    res
}

fn poly_eval(p: &[u64], x: u64) -> u64 {
    let mut acc = 0u64;
    for &c in p.iter().rev() {
        acc = add_mod(mul_mod(acc, x), c);
    }
    acc
}

/// Berlekamp-Massey algorithm over F_{Q64}.
/// Returns the locator polynomial Lambda(z) = 1 + c_1 z + ... + c_L z^L.
pub fn berlekamp_massey(s: &[u64]) -> Vec<u64> {
    let mut c = vec![1u64]; // current connection polynomial
    let mut b = vec![1u64]; // previous connection polynomial
    let mut l = 0usize;
    let mut m = 1usize;
    let mut b_disc = 1u64;

    for n in 0..s.len() {
        let mut d = s[n];
        for i in 1..=l {
            if i < c.len() {
                d = add_mod(d, mul_mod(c[i], s[n - i]));
            }
        }
        if d == 0 {
            m += 1;
        } else {
            let t = c.clone();
            let coef = mul_mod(d, inv_mod(b_disc));
            let needed = b.len() + m;
            if c.len() < needed {
                c.resize(needed, 0);
            }
            for i in 0..b.len() {
                c[i + m] = sub_mod(c[i + m], mul_mod(coef, b[i]));
            }
            if 2 * l <= n {
                l = n + 1 - l;
                b = t;
                b_disc = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }
    poly_trim(&mut c);
    c
}

/// Cantor-Zassenhaus root finding for a monic square-free polynomial whose roots all lie in F_{Q64}.
pub fn find_roots(mut f: Vec<u64>, rng_state: &mut u64) -> Vec<u64> {
    poly_trim(&mut f);
    if f.len() <= 1 {
        return vec![];
    }
    // Make monic
    if let Some(&lead) = f.last() {
        if lead != 1 {
            let inv = inv_mod(lead);
            for c in &mut f {
                *c = mul_mod(*c, inv);
            }
        }
    }
    let mut roots = Vec::with_capacity(f.len() - 1);
    let mut stack = vec![f];
    let half_qm1 = (Q64 - 1) >> 1;

    while let Some(cur) = stack.pop() {
        let deg = cur.len() - 1;
        if deg == 0 {
            continue;
        }
        if deg == 1 {
            roots.push(neg_mod(cur[0]));
            continue;
        }
        // Check root at 0
        if cur[0] == 0 {
            roots.push(0);
            stack.push(cur[1..].to_vec());
            continue;
        }
        // Equal-degree splitting via (x + a)^((q-1)/2) - 1 mod cur
        let mut split_done = false;
        for _attempt in 0..64 {
            *rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = (*rng_state) % Q64;
            let base = vec![a, 1u64]; // x + a
            let mut g = poly_pow_mod(&base, half_qm1, &cur);
            if g.is_empty() {
                g.push(neg_mod(1));
            } else {
                g[0] = sub_mod(g[0], 1);
            }
            poly_trim(&mut g);
            let d = poly_gcd(&cur, &g);
            if d.len() > 1 && d.len() < cur.len() {
                let (q_poly, _) = poly_divmod(&cur, &d);
                stack.push(d);
                stack.push(q_poly);
                split_done = true;
                break;
            }
        }
        if !split_done {
            // Failed to split -> polynomial does not split completely over F_q (overflow!)
            return vec![];
        }
    }
    roots
}

/// Full Checkpoint v1 decoder:
/// Given S[0..2K], returns Some(Vec<(pointer_u64, delta_i64)>) if exact decoding succeeds,
/// or None on capacity overflow (k > K).
pub fn decode_power_sums(s: &[u64]) -> Option<Vec<(u64, i64)>> {
    if s.iter().all(|&x| x == 0) {
        return Some(vec![]);
    }
    let lambda = berlekamp_massey(s);
    let k = lambda.len().saturating_sub(1);
    if k == 0 || 2 * k > s.len() {
        return None;
    }

    // Reciprocal polynomial R(x) = x^k * Lambda(1/x) = prod (x - p_i)
    let mut recip = vec![0u64; k + 1];
    for i in 0..=k {
        recip[k - i] = lambda[i];
    }

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let roots = find_roots(recip, &mut rng);
    if roots.len() != k {
        return None;
    }

    // Forney's formula:
    // N(z) = (sum_{m=0}^{k-1} S[m] z^m) * Lambda(z) mod z^k
    let mut n_poly = vec![0u64; k];
    for i in 0..k {
        let mut acc = 0u64;
        for j in 0..=i {
            acc = add_mod(acc, mul_mod(s[j], lambda[i - j]));
        }
        n_poly[i] = acc;
    }

    // Formal derivative Lambda'(z)
    let mut lambda_deriv = vec![0u64; k];
    for i in 1..=k {
        lambda_deriv[i - 1] = mul_mod(i as u64, lambda[i]);
    }

    let mut result = Vec::with_capacity(k);
    for &p in &roots {
        if p == 0 {
            return None;
        }
        let inv_p = inv_mod(p);
        let num = mul_mod(neg_mod(p), poly_eval(&n_poly, inv_p));
        let den = poly_eval(&lambda_deriv, inv_p);
        if den == 0 {
            return None;
        }
        let delta_f = mul_mod(num, inv_mod(den));
        let delta = decode_signed(delta_f);
        if delta == 0 {
            return None;
        }
        result.push((p, delta));
    }

    // Verify all 2K power sums exactly match
    for (m, &expected) in s.iter().enumerate() {
        let mut check = 0u64;
        for &(p, delta) in &result {
            let pm = pow_mod(p, m as u64);
            check = add_mod(check, mul_mod(encode_signed(delta), pm));
        }
        if check != expected {
            return None;
        }
    }

    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bm_forney_roundtrip() {
        let items: Vec<(u64, i64)> = vec![
            (0x0000_6000_0123_4000, 3),
            (0x0000_6000_0123_4080, -3), // opposite-sign zero-sum!
            (0x0000_6000_0999_8800, -1),
            (0x0000_7fff_abcd_0010, 42),
            (0x0000_0001_0400_1200, -17),
        ];
        const K: usize = 16;
        let mut s = vec![0u64; 2 * K];
        for &(p, d) in &items {
            let df = encode_signed(d);
            let mut pm = 1u64;
            for m in 0..2 * K {
                s[m] = add_mod(s[m], mul_mod(df, pm));
                pm = mul_mod(pm, p);
            }
        }
        // Add transient matter + antimatter pairs that must annihilate!
        for t in 0..500u64 {
            let tp = 0x0000_6000_1000_0000 + t * 64;
            let mut pm = 1u64;
            for m in 0..2 * K {
                s[m] = add_mod(s[m], pm);
                s[m] = sub_mod(s[m], pm);
                pm = mul_mod(pm, tp);
            }
        }
        let mut decoded = decode_power_sums(&s).expect("must decode");
        decoded.sort_unstable();
        let mut expected = items.clone();
        expected.sort_unstable();
        assert_eq!(decoded, expected);
    }
}
