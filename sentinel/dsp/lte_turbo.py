"""Pure-Python 3GPP TS 36.212 LTE Turbo FEC (K=1408, D=1412, E=7200) & CRC-24A.

Used by the DJI OcuSync 2/3/4 DroneID decoder without requiring external C
compilers or libturbofec binaries on Windows or Linux.

Convention:
  Soft LLR sign follows libturbofec / OcuSync decoders:
    LLR > 0  =>  bit 1 is more likely
    LLR < 0  =>  bit 0 is more likely
"""

from __future__ import annotations

import numpy as np

# 3GPP TS 36.212 Table 5.1.3-3 #104 for K = 1408 (176 transport bytes = 173 payload + 3 CRC-24A)
LTE_K = 1408
LTE_D = 1412  # K + 4 trellis termination slots
LTE_E = 7200  # 6 OFDM data symbols * 600 subcarriers * 2 QPSK bits
LTE_F1 = 43
LTE_F2 = 88

# 3GPP TS 36.212 Table 5.1.4-1 inter-column permutation for C_TC = 32
_SUBBLOCK_PERM = (
    0, 16, 8, 24, 4, 20, 12, 28,
    2, 18, 10, 26, 6, 22, 14, 30,
    1, 17, 9, 25, 5, 21, 13, 29,
    3, 19, 11, 27, 7, 23, 15, 31,
)

# Precomputed QPP interleaver tables for K = 1408
_PI_IDX = np.array(
    [(LTE_F1 * i + LTE_F2 * i * i) % LTE_K for i in range(LTE_K)],
    dtype=np.int32,
)
_PI_INV = np.empty(LTE_K, dtype=np.int32)
_PI_INV[_PI_IDX] = np.arange(LTE_K, dtype=np.int32)


def _build_rsc_tables() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Build 8-state RSC trellis for G(D) = [1, (1 + D + D^3)/(1 + D^2 + D^3)].

    State encoding: state = (s1 << 2) | (s2 << 1) | s3, where:
      s1 = D^1 register, s2 = D^2 register, s3 = D^3 register.
    Returns:
      next_state[s][u] -> next state for input bit u in {0, 1}
      parity_bit[s][u] -> parity output z in {0, 1}
    """
    next_state: list[tuple[int, int]] = []
    parity_bit: list[tuple[int, int]] = []
    for s in range(8):
        s1 = (s >> 2) & 1
        s2 = (s >> 1) & 1
        s3 = s & 1
        fb = s2 ^ s3
        ns = []
        pb = []
        for u in (0, 1):
            a = u ^ fb
            z = a ^ s1 ^ s3
            ns.append((a << 2) | (s1 << 1) | s2)
            pb.append(z)
        next_state.append((ns[0], ns[1]))
        parity_bit.append((pb[0], pb[1]))
    return next_state, parity_bit


_NEXT_STATE, _PARITY_BIT = _build_rsc_tables()


def _build_rate_match_map(
    d_len: int = LTE_D, e_len: int = LTE_E, rv_idx: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact 3GPP TS 36.212 §5.1.4.1 circular-buffer mapping.

    Returns arrays `(stream_ids, bit_indices)` of length `e_len`, where each
    output bit `k` maps to `d[stream_ids[k]][bit_indices[k]]`.
    """
    c_tc = 32
    r_tc = (d_len + c_tc - 1) // c_tc  # 45 for D=1412
    k_pi = r_tc * c_tc  # 1440
    n_d = k_pi - d_len  # 28 dummy NULL slots

    # Sub-block interleaver for d0 and d1:
    # Matrix is filled row-by-row with n_d NULLs (-1), then d[0..d_len-1].
    # Read column-by-column in _SUBBLOCK_PERM order.
    mat = np.full(k_pi, -1, dtype=np.int32)
    mat[n_d:] = np.arange(d_len, dtype=np.int32)
    mat2d = mat.reshape(r_tc, c_tc)

    v0 = np.empty(k_pi, dtype=np.int32)
    for col_out, col_in in enumerate(_SUBBLOCK_PERM):
        v0[col_out * r_tc : (col_out + 1) * r_tc] = mat2d[:, col_in]
    v1 = v0.copy()

    # Sub-block interleaver for d2 (TS 36.212 §5.1.4.1.1):
    # pi(k) = (P[floor(k / R)] + C * (k mod R) + 1) mod K_pi
    v2 = np.empty(k_pi, dtype=np.int32)
    for k in range(k_pi):
        col = _SUBBLOCK_PERM[k // r_tc]
        row = k % r_tc
        src = (col + c_tc * row + 1) % k_pi
        v2[k] = mat[src]

    # Bit collection into circular buffer w of length K_w = 3 * K_pi = 4320
    k_w = 3 * k_pi
    w_stream = np.empty(k_w, dtype=np.int8)
    w_index = np.empty(k_w, dtype=np.int32)

    w_stream[:k_pi] = 0
    w_index[:k_pi] = v0

    w_stream[k_pi::2] = 1
    w_index[k_pi::2] = v1

    w_stream[k_pi + 1 :: 2] = 2
    w_index[k_pi + 1 :: 2] = v2

    # Bit selection starting position k0 (TS 36.212 §5.1.4.1.2)
    n_cb = k_w
    ceil_val = (n_cb + 8 * r_tc - 1) // (8 * r_tc)
    k0 = r_tc * (2 * ceil_val * rv_idx + 2)

    out_stream = np.empty(e_len, dtype=np.int8)
    out_index = np.empty(e_len, dtype=np.int32)
    j = 0
    k = 0
    while k < e_len:
        pos = (k0 + j) % n_cb
        idx = w_index[pos]
        if idx >= 0:
            out_stream[k] = w_stream[pos]
            out_index[k] = idx
            k += 1
        j += 1
    return out_stream, out_index


_RM_STREAM_RV0, _RM_INDEX_RV0 = _build_rate_match_map(LTE_D, LTE_E, rv_idx=0)


def crc24a(data: bytes) -> int:
    """Compute 3GPP TS 36.212 CRC-24A (polynomial 0x1864CFB)."""
    crc = 0
    poly = 0x864CFB
    for byte in data:
        crc ^= byte << 16
        for _ in range(8):
            if crc & 0x800000:
                crc = ((crc << 1) ^ poly) & 0xFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFF
    return crc


def append_crc24a(payload_173: bytes) -> bytes:
    """Append big-endian 3-byte CRC-24A to a 173-byte block -> 176 bytes."""
    if len(payload_173) != 173:
        raise ValueError(f"Expected 173 bytes before CRC-24A, got {len(payload_173)}")
    c = crc24a(payload_173)
    return payload_173 + bytes([(c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF])


def _rsc_encode(bits: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """Encode K bits with the 3GPP RSC encoder and terminate to state 0."""
    n = bits.size
    parity = np.empty(n, dtype=np.uint8)
    state = 0
    ns = _NEXT_STATE
    pb = _PARITY_BIT
    for i in range(n):
        u = int(bits[i])
        parity[i] = pb[state][u]
        state = ns[state][u]

    # 3 termination steps: feedback input x_k = s2 ^ s3 forces shift-register input a = 0
    tail_x: list[int] = []
    tail_z: list[int] = []
    for _ in range(3):
        s1 = (state >> 2) & 1
        s2 = (state >> 1) & 1
        s3 = state & 1
        xk = s2 ^ s3
        zk = s1 ^ s3
        tail_x.append(xk)
        tail_z.append(zk)
        state = (s1 << 1) | s2
    return parity, tail_x, tail_z


def lte_turbo_encode(transport_176: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode a 176-byte (1408-bit) LTE transport block into (d0, d1, d2) of length 1412."""
    if len(transport_176) != 176:
        raise ValueError(f"Expected 176 bytes, got {len(transport_176)}")
    bits = np.unpackbits(np.frombuffer(transport_176, dtype=np.uint8))  # MSB-first
    bits_int = bits[_PI_IDX]

    z1, tx1, tz1 = _rsc_encode(bits)
    z2, tx2, tz2 = _rsc_encode(bits_int)

    d0 = np.empty(LTE_D, dtype=np.uint8)
    d1 = np.empty(LTE_D, dtype=np.uint8)
    d2 = np.empty(LTE_D, dtype=np.uint8)

    d0[:LTE_K] = bits
    d1[:LTE_K] = z1
    d2[:LTE_K] = z2

    # TS 36.212 §5.1.3.2.2 tail bit distribution
    d0[LTE_K] = tx1[0]
    d1[LTE_K] = tz1[0]
    d2[LTE_K] = tx1[1]

    d0[LTE_K + 1] = tz1[1]
    d1[LTE_K + 1] = tx1[2]
    d2[LTE_K + 1] = tz1[2]

    d0[LTE_K + 2] = tx2[0]
    d1[LTE_K + 2] = tz2[0]
    d2[LTE_K + 2] = tx2[1]

    d0[LTE_K + 3] = tz2[1]
    d1[LTE_K + 3] = tx2[2]
    d2[LTE_K + 3] = tz2[2]

    return d0, d1, d2


def lte_rate_match(
    d0: np.ndarray, d1: np.ndarray, d2: np.ndarray
) -> np.ndarray:
    """Rate-match (d0, d1, d2) of length 1412 to E=7200 coded bits (RV=0)."""
    streams = (d0, d1, d2)
    out = np.empty(LTE_E, dtype=np.uint8)
    for sid in (0, 1, 2):
        mask = _RM_STREAM_RV0 == sid
        out[mask] = streams[sid][_RM_INDEX_RV0[mask]]
    return out


def lte_rate_dematch(
    llr_7200: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rate-dematch E=7200 soft LLRs into (d0_llr, d1_llr, d2_llr) of length 1412."""
    llr = np.asarray(llr_7200, dtype=np.float32)
    if llr.size != LTE_E:
        raise ValueError(f"Expected {LTE_E} LLRs, got {llr.size}")
    d0 = np.zeros(LTE_D, dtype=np.float32)
    d1 = np.zeros(LTE_D, dtype=np.float32)
    d2 = np.zeros(LTE_D, dtype=np.float32)
    out = (d0, d1, d2)
    for sid in (0, 1, 2):
        mask = _RM_STREAM_RV0 == sid
        np.add.at(out[sid], _RM_INDEX_RV0[mask], llr[mask])
    return d0, d1, d2


def _max_log_map_siso(
    sys_llr: list[float],
    par_llr: list[float],
    apr_llr: list[float],
    tail_x: tuple[float, float, float],
    tail_z: tuple[float, float, float],
) -> list[float]:
    """Fast unrolled 8-state Max-Log-MAP SISO decoder for 3GPP RSC (octal 13/15).

    Sign convention: positive LLR favors bit 1; negative LLR favors bit 0.
    Branch metric for (u, z) in {0, 1}:
      bm = 0.5 * ((2*u - 1) * (sys + apr) + (2*z - 1) * par)
    To save ops, we scale by 2 (and halve the final LLR difference):
      g1(u=1, z=1) = +L_u + L_p,  g2(u=1, z=0) = +L_u - L_p,
      g3(u=0, z=1) = -L_u + L_p,  g4(u=0, z=0) = -L_u - L_p.

    Exact transitions (pre-expanded for speed):
      state s -> (ns0, p0) for u=0, (ns1, p1) for u=1:
        s=0: u=0 -> (0, 0), u=1 -> (4, 1)
        s=1: u=0 -> (4, 0), u=1 -> (0, 1)
        s=2: u=0 -> (5, 1), u=1 -> (1, 0)
        s=3: u=0 -> (1, 1), u=1 -> (5, 0)
        s=4: u=0 -> (2, 1), u=1 -> (6, 0)
        s=5: u=0 -> (6, 1), u=1 -> (2, 0)
        s=6: u=0 -> (7, 0), u=1 -> (3, 1)
        s=7: u=0 -> (3, 0), u=1 -> (7, 1)
    """
    n_info = len(sys_llr)
    n_tot = n_info + 3
    neg_inf = -1e18

    # Build combined input + tail sequences
    lu_list = [sys_llr[k] + apr_llr[k] for k in range(n_info)]
    lp_list = list(par_llr)
    lu_list.extend(tail_x)
    lp_list.extend(tail_z)

    # Forward recursion (store normalized alpha for k = 0 .. n_tot)
    a0 = 0.0
    a1 = a2 = a3 = a4 = a5 = a6 = a7 = neg_inf
    alphas: list[tuple[float, float, float, float, float, float, float, float]] = [
        (a0, a1, a2, a3, a4, a5, a6, a7)
    ]

    for k in range(n_tot):
        lu = lu_list[k]
        lp = lp_list[k]
        # Branch metrics (scaled by 2):
        # pp = +lu + lp (u=1,z=1), pm = +lu - lp (u=1,z=0)
        # mp = -lu + lp (u=0,z=1), mm = -lu - lp (u=0,z=0)
        pp = lu + lp
        pm = lu - lp
        mp = -pm
        mm = -pp

        # Incoming transitions to each next state ns:
        # ns=0: (s=0,u=0,p=0)->mm, (s=1,u=1,p=1)->pp
        n0 = a0 + mm if (a0 + mm) >= (a1 + pp) else a1 + pp
        # ns=1: (s=3,u=0,p=1)->mp, (s=2,u=1,p=0)->pm
        n1 = a3 + mp if (a3 + mp) >= (a2 + pm) else a2 + pm
        # ns=2: (s=4,u=0,p=1)->mp, (s=5,u=1,p=0)->pm
        n2 = a4 + mp if (a4 + mp) >= (a5 + pm) else a5 + pm
        # ns=3: (s=7,u=0,p=0)->mm, (s=6,u=1,p=1)->pp
        n3 = a7 + mm if (a7 + mm) >= (a6 + pp) else a6 + pp
        # ns=4: (s=1,u=0,p=0)->mm, (s=0,u=1,p=1)->pp
        n4 = a1 + mm if (a1 + mm) >= (a0 + pp) else a0 + pp
        # ns=5: (s=2,u=0,p=1)->mp, (s=3,u=1,p=0)->pm
        n5 = a2 + mp if (a2 + mp) >= (a3 + pm) else a3 + pm
        # ns=6: (s=5,u=0,p=1)->mp, (s=4,u=1,p=0)->pm
        n6 = a5 + mp if (a5 + mp) >= (a4 + pm) else a4 + pm
        # ns=7: (s=6,u=0,p=0)->mm, (s=7,u=1,p=1)->pp
        n7 = a6 + mm if (a6 + mm) >= (a7 + pp) else a7 + pp

        # Normalize to keep float magnitudes bounded
        a0 = 0.0
        a1 = n1 - n0
        a2 = n2 - n0
        a3 = n3 - n0
        a4 = n4 - n0
        a5 = n5 - n0
        a6 = n6 - n0
        a7 = n7 - n0
        alphas.append((a0, a1, a2, a3, a4, a5, a6, a7))

    # Backward recursion (terminated at state 0) + extrinsic LLR output
    b0 = 0.0
    b1 = b2 = b3 = b4 = b5 = b6 = b7 = neg_inf
    ext_out = [0.0] * n_info

    for k in range(n_tot - 1, -1, -1):
        lu = lu_list[k]
        lp = lp_list[k]
        pp = lu + lp
        pm = lu - lp
        mp = -pm
        mm = -pp

        if k < n_info:
            a0, a1, a2, a3, a4, a5, a6, a7 = alphas[k]
            # u = 1 branches:
            # (s0->4,pp), (s1->0,pp), (s2->1,pm), (s3->5,pm),
            # (s4->6,pm), (s5->2,pm), (s6->3,pp), (s7->7,pp)
            m1 = a0 + pp + b4
            t = a1 + pp + b0
            if t > m1: m1 = t
            t = a2 + pm + b1
            if t > m1: m1 = t
            t = a3 + pm + b5
            if t > m1: m1 = t
            t = a4 + pm + b6
            if t > m1: m1 = t
            t = a5 + pm + b2
            if t > m1: m1 = t
            t = a6 + pp + b3
            if t > m1: m1 = t
            t = a7 + pp + b7
            if t > m1: m1 = t

            # u = 0 branches:
            # (s0->0,mm), (s1->4,mm), (s2->5,mp), (s3->1,mp),
            # (s4->2,mp), (s5->6,mp), (s6->7,mm), (s7->3,mm)
            m0 = a0 + mm + b0
            t = a1 + mm + b4
            if t > m0: m0 = t
            t = a2 + mp + b5
            if t > m0: m0 = t
            t = a3 + mp + b1
            if t > m0: m0 = t
            t = a4 + mp + b2
            if t > m0: m0 = t
            t = a5 + mp + b6
            if t > m0: m0 = t
            t = a6 + mm + b7
            if t > m0: m0 = t
            t = a7 + mm + b3
            if t > m0: m0 = t

            # Posterior LLR = 0.5 * (m1 - m0); Extrinsic = Posterior - sys - apr
            post = 0.5 * (m1 - m0)
            # Standard 0.75 Max-Log-MAP extrinsic scaling factor improves BER ~0.3 dB
            ext_out[k] = 0.75 * (post - lu)

        # Update beta for state k from beta at k+1:
        # s=0: u=0->(0,mm), u=1->(4,pp)
        nb0 = b0 + mm if (b0 + mm) >= (b4 + pp) else b4 + pp
        # s=1: u=0->(4,mm), u=1->(0,pp)
        nb1 = b4 + mm if (b4 + mm) >= (b0 + pp) else b0 + pp
        # s=2: u=0->(5,mp), u=1->(1,pm)
        nb2 = b5 + mp if (b5 + mp) >= (b1 + pm) else b1 + pm
        # s=3: u=0->(1,mp), u=1->(5,pm)
        nb3 = b1 + mp if (b1 + mp) >= (b5 + pm) else b5 + pm
        # s=4: u=0->(2,mp), u=1->(6,pm)
        nb4 = b2 + mp if (b2 + mp) >= (b6 + pm) else b6 + pm
        # s=5: u=0->(6,mp), u=1->(2,pm)
        nb5 = b6 + mp if (b6 + mp) >= (b2 + pm) else b2 + pm
        # s=6: u=0->(7,mm), u=1->(3,pp)
        nb6 = b7 + mm if (b7 + mm) >= (b3 + pp) else b3 + pp
        # s=7: u=0->(3,mm), u=1->(7,pp)
        nb7 = b3 + mm if (b3 + mm) >= (b7 + pp) else b7 + pp

        b0 = 0.0
        b1 = nb1 - nb0
        b2 = nb2 - nb0
        b3 = nb3 - nb0
        b4 = nb4 - nb0
        b5 = nb5 - nb0
        b6 = nb6 - nb0
        b7 = nb7 - nb0

    return ext_out


def lte_turbo_decode(
    d0_llr: np.ndarray,
    d1_llr: np.ndarray,
    d2_llr: np.ndarray,
    iterations: int = 8,
    early_stop_crc24a: bool = True,
) -> tuple[bytes, bool, int]:
    """Decode rate-dematched (d0, d1, d2) LLRs into 176 bytes with optional CRC-24A early stop.

    Returns:
      (decoded_176_bytes, crc24a_valid, iterations_used)
    """
    if d0_llr.size != LTE_D or d1_llr.size != LTE_D or d2_llr.size != LTE_D:
        raise ValueError(f"Expected length {LTE_D} streams")

    # Normalize LLR scale for numerical stability
    mag = float(np.percentile(np.abs(d0_llr[:LTE_K]), 90))
    scale = 4.0 / max(mag, 1e-6)
    d0 = (d0_llr * scale).astype(np.float64)
    d1 = (d1_llr * scale).astype(np.float64)
    d2 = (d2_llr * scale).astype(np.float64)

    sys1 = d0[:LTE_K].tolist()
    par1 = d1[:LTE_K].tolist()
    sys2 = d0[:LTE_K][_PI_IDX].tolist()
    par2 = d2[:LTE_K].tolist()

    # Unpack TS 36.212 tail LLRs for RSC1 and RSC2
    t1_x = (float(d0[LTE_K]), float(d2[LTE_K]), float(d1[LTE_K + 1]))
    t1_z = (float(d1[LTE_K]), float(d0[LTE_K + 1]), float(d2[LTE_K + 1]))
    t2_x = (float(d0[LTE_K + 2]), float(d2[LTE_K + 2]), float(d1[LTE_K + 3]))
    t2_z = (float(d1[LTE_K + 2]), float(d0[LTE_K + 3]), float(d2[LTE_K + 3]))

    pi_list = _PI_IDX.tolist()
    pi_inv_list = _PI_INV.tolist()
    apr1 = [0.0] * LTE_K
    decoded_bytes = b"\x00" * 176

    for it in range(1, max(1, iterations) + 1):
        ext1 = _max_log_map_siso(sys1, par1, apr1, t1_x, t1_z)
        apr2 = [ext1[i] for i in pi_list]
        ext2 = _max_log_map_siso(sys2, par2, apr2, t2_x, t2_z)
        apr1 = [ext2[i] for i in pi_inv_list]

        # Hard decision: LLR > 0 -> bit 1, LLR <= 0 -> bit 0
        post_bits = np.fromiter(
            (1 if (sys1[i] + ext1[i] + apr1[i]) > 0.0 else 0 for i in range(LTE_K)),
            dtype=np.uint8,
            count=LTE_K,
        )
        decoded_bytes = np.packbits(post_bits).tobytes()
        if early_stop_crc24a and crc24a(decoded_bytes) == 0:
            return decoded_bytes, True, it

    return decoded_bytes, crc24a(decoded_bytes) == 0, max(1, iterations)
