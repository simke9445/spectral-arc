//! Exhaustive algebraic invariant tests for F_{2^31 - 1} and Degree-2 Berlekamp-Massey peeling.

use spectral_arc::field31::{
    Bucket31, BucketDecode31, Q31, add_lazy, add_mod, bipartite_hashes, clone_powers,
    decode_bucket, decode_signed, drop_powers, encode_signed, inv_mod, mul_lazy, mul_mod,
    peel_table, reduce_exact, signed_delta_powers, sqrt_mod,
};
use std::collections::HashSet;

#[test]
fn test_mul_lazy_never_exceeds_q31_and_matches_exact() {
    let edges = [0, 1, 2, 3, Q31 / 2, Q31 - 2, Q31 - 1, Q31];
    for &a in &edges {
        for &b in &edges {
            let lazy = mul_lazy(a, b);
            assert!(lazy <= Q31, "mul_lazy({a}, {b}) = {lazy} > Q31");
            assert_eq!(reduce_exact(lazy), mul_mod(reduce_exact(a), reduce_exact(b)));
        }
    }
    let mut rng = 0x1234_5678_9abc_def0u64;
    for _ in 0..50_000 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let a = (rng as u32) & Q31;
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let b = (rng as u32) & Q31;
        let lazy = mul_lazy(a, b);
        assert!(lazy <= Q31);
        assert_eq!(reduce_exact(lazy), mul_mod(reduce_exact(a), reduce_exact(b)));
    }
}

#[test]
fn test_add_lazy_invariant_no_u32_overflow() {
    let acc_edges = [0, 1, Q31 - 1, Q31, Q31 + 1];
    let val_edges = [0, 1, Q31 - 1, Q31];
    for &acc in &acc_edges {
        for &v in &val_edges {
            let next = add_lazy(acc, v);
            assert!(next <= Q31 + 1, "add_lazy({acc}, {v}) = {next} > Q31 + 1");
            assert_eq!(reduce_exact(next), add_mod(reduce_exact(acc), reduce_exact(v)));
        }
    }
}

#[test]
fn test_simd_and_scalar_bit_identical() {
    let mut b_simd = Bucket31 {
        s: [Q31 + 1, Q31, Q31 - 1, 0],
    };
    let mut b_scalar = b_simd;
    let mut rng = 0xdead_beef_cafe_babeu64;
    for _ in 0..5_000 {
        let mut v = [0u32; 4];
        for lane in &mut v {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *lane = (rng as u32) & Q31;
        }
        b_simd.add_powers(v);
        b_scalar.add_powers_scalar(v);
        assert_eq!(b_simd, b_scalar, "SIMD fold diverged from scalar fold!");
    }
}

#[test]
fn test_sqrt_and_inverse_identities() {
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..5_000 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = ((rng as u32) % (Q31 - 1)) + 1;
        assert_eq!(mul_mod(x, inv_mod(x)), 1);
        let sq = mul_mod(x, x);
        let r = sqrt_mod(sq).expect("x^2 must be a quadratic residue");
        assert!(r == x || r == Q31 - x);
        // -sq is a quadratic non-residue because Q31 === 3 (mod 4)
        assert!(sqrt_mod(Q31 - sq).is_none());
    }
}

#[test]
fn test_signed_roundtrip_and_zero_sum_degree2() {
    for &d in &[1i64, -1, 42, -42, 10_000_000, -10_000_000, (Q31 as i64) / 2, -((Q31 as i64) / 2)] {
        assert_eq!(decode_signed(encode_signed(d)), d);
    }

    // Opposite-sign zero-sum collision: delta1 + delta2 == 0 => S0 == 0!
    let mut b = Bucket31::default();
    b.add_powers(clone_powers(7));
    b.add_powers(drop_powers(1_234_567));
    b.canonicalize();
    assert_eq!(b.s[0], 0);
    match decode_bucket(&b, |_, _| true) {
        BucketDecode31::Two(x, y) => {
            let mut got = vec![x, y];
            got.sort_unstable();
            assert_eq!(got, vec![(7, 1), (1_234_567, -1)]);
        }
        other => panic!("expected Two, got {other:?}"),
    }
}

#[test]
fn test_degree2_peeling_155pct_capacity() {
    const B: usize = 2048;
    const N: usize = 3174; // 1.55 * B (well above standard 3-hash IBLT's 0.81 * B!)
    let half = B / 2;
    let half_mask = half - 1;
    let mut buckets = vec![Bucket31::default(); B];
    let mut live = HashSet::with_capacity(N);
    let mut expected = Vec::with_capacity(N);

    for i in 0..N {
        let id = (i as u32) + 1;
        let delta = if i % 2 == 0 {
            (i as i64 % 11) + 1
        } else {
            -((i as i64 % 11) + 1)
        };
        live.insert(id);
        expected.push((id, delta));
        let (h1, h2) = bipartite_hashes(id, half_mask, half);
        let pw = signed_delta_powers(id, delta);
        buckets[h1].add_powers(pw);
        buckets[h2].add_powers(pw);
    }

    // Inject 20,000 transient pairs that must annihilate completely
    for t in 1..=20_000u32 {
        let id = 1_000_000 + t;
        let (h1, h2) = bipartite_hashes(id, half_mask, half);
        let cp = clone_powers(id);
        let dp = drop_powers(id);
        buckets[h1].add_powers(cp);
        buckets[h2].add_powers(cp);
        buckets[h1].add_powers(dp);
        buckets[h2].add_powers(dp);
    }

    let mut decoded =
        peel_table(&mut buckets, |id| live.contains(&id)).expect("1.55x B must peel cleanly");
    decoded.sort_unstable();
    expected.sort_unstable();
    assert_eq!(decoded, expected);
}

#[test]
fn test_deterministic_triple_parallel_edge_gauss_recovery() {
    // Deterministic birthday-paradox triple parallel edge discovered on `B = 2048`:
    // IDs `[10053, 10736, 11164]` all hash to the exact same `(h1 = 656, h2 = 1028)` pair,
    // creating a Degree-3 residual 2-bucket component that Degree-2 peeling alone cannot resolve.
    const B: usize = 2048;
    const HALF: usize = B / 2;
    const HALF_MASK: usize = HALF - 1;
    let triple: [(u32, i64); 3] = [(10053, 1), (10736, -1), (11164, 3)];
    let (h1_0, h2_0) = bipartite_hashes(triple[0].0, HALF_MASK, HALF);
    for &(id, _) in &triple[1..] {
        assert_eq!(bipartite_hashes(id, HALF_MASK, HALF), (h1_0, h2_0));
    }

    let mut table = vec![Bucket31::default(); B];
    for &(id, delta) in &triple {
        let p = signed_delta_powers(id, delta);
        table[h1_0].add_powers(p);
        table[h2_0].add_powers(p);
    }

    // Degree-2 peeling leaves the 2 residual buckets untouched.
    assert_eq!(peel_table(&mut table, |_| true), Err(2));

    // Exact full-column-rank F_{Q31} Gaussian elimination recovers all 3 deltas uniquely
    // and peels every bucket to exact zero!
    let cands: Vec<u32> = triple.iter().map(|&(id, _)| id).collect();
    let mut recovered = Vec::new();
    let solved = spectral_arc::field31::solve_residual_gauss(&mut table, &cands, &mut recovered)
        .expect("full-rank triple parallel edge must solve uniquely");
    assert_eq!(solved, 3);
    assert!(table.iter().all(|b| b.is_zero()));
    recovered.sort_unstable();
    let mut expected = triple.to_vec();
    expected.sort_unstable();
    assert_eq!(recovered, expected);
}
