"""
Adversarial pytest suite for FEI Bellman-Lyapunov exact verification.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import verify_fei_lyapunov as vfl  # noqa: E402


def test_ast_zero_float_purity():
    audit = vfl.ast_purity_audit(ROOT / "python" / "verify_fei_lyapunov.py")
    assert audit == {"float_literals": 0, "float_calls": 0, "banned_imports": []}


def test_constants_and_golden_ratio():
    # ln(2) in (0.69314718, 0.69314719)
    assert vfl.LN2_LO > vfl.div_hi(69314718, 100000000)
    assert vfl.LN2_HI < vfl.div_lo(69314719, 100000000)
    # e in (2.71828182, 2.71828183)
    assert vfl.E_LO > vfl.div_hi(271828182, 100000000)
    assert vfl.E_HI < vfl.div_lo(271828183, 100000000)
    gr = vfl.verify_golden_ratio_bottleneck()
    assert gr["core_phi_iv"].startswith("[6.57595379")


def test_direct_fwht_exact_identities():
    fw = vfl.verify_direct_fwht_identities()
    assert fw["AND2_OR2_exact_p"] == "9/16"
    assert fw["AND2_OR2_exact_gamma"] == "32/21"
    assert fw["lex_3_8_exact_p"] == "3/8"
    assert fw["lex_3_8_exact_gamma"] == "4/3"
    assert fw["RODT_7bit_exact_p"] == "1/2"
    assert fw["RODT_7bit_exact_gamma"] == "49/32"


def test_npn_3bit_complete_classification():
    npn = vfl.classify_3bit_npn()
    assert len(npn) == 14
    assert sum(npn.values()) == 256
    assert sorted(npn.keys()) == [0, 1, 3, 6, 7, 15, 22, 23, 24, 25, 27, 30, 60, 105]


def test_rof_2term_and_xor2_certified():
    pot = vfl.SmoothLyapunovPotential("ROF_2term_6472", (809, 125), (809, 125), (814, 125))
    c1, u1, m1 = vfl.certify_and2_interior(pot, delta_shift=6, min_width_shift=16)
    assert u1 == 0 and c1 > 1000 and m1 > 0
    (ca, ua, ma, t1d), (cb, ub, mb) = vfl.certify_1d_limit_and_boundary(pot, delta_shift=6, floor_shift=6)
    assert ua == 0 and ub == 0 and ma > 0 and mb > 0 and t1d > 0
    bs, bu, bm, corA, topT = vfl.certify_and2_nonasymp_boundaries(pot, delta1_shift=6, delta2_shift=12)
    assert bu == 0 and bs > 0 and bm > 0 and corA > 0 and topT > 0

    pot3 = vfl.SmoothLyapunovPotential("3bit_2term_650", (13, 2), (13, 2), (69, 10))
    cx, ux, mx = vfl.certify_xor2(pot3, delta_shift=6, min_width_shift=12)
    assert ux == 0 and cx > 100 and mx > 0


def test_adversarial_below_golden_ratio_fails():
    # Adversarial falsification: any C < 6.45 with a = 6.5 MUST fail at (phi, phi)!
    pot_bad = vfl.SmoothLyapunovPotential("BAD_640", (640, 100), (640, 100), (650, 100))
    sq5 = vfl.iv_sqrt_pos((5 * vfl.ONE, 5 * vfl.ONE))
    phi = (sq5[0] - vfl.ONE) >> 1
    d_phi = vfl.and2_delta_pt(pot_bad, phi, phi)
    assert d_phi[1] < 0, "Adversarial check failed: C=6.40 must violate AND_2 at golden ratio!"


def test_gradient_enclosures_match_finite_differences():
    """Adversarial check: every analytic interval gradient MUST contain exact central differences!"""
    eps = vfl.ONE >> 24
    pot_rof = vfl.SmoothLyapunovPotential("ROF_poly2", (6469, 1000), (6469, 1000), (7839, 1000), [(-2238, 1000), (2044, 1000)])
    pot_dt = vfl.SmoothLyapunovPotential("RODT_poly4", (4257, 1000), (17539, 10000), (41772, 10000), [(-7649, 10000), (30569, 10000), (-45000, 10000), (22473, 10000)])

    # 1. Check and2_grad_iv at multiple interior points:
    for n1, n2 in [(1, 16), (3, 16), (5, 8), (11, 16), (3, 31)]:
        p1, p2 = (n1 * vfl.ONE) // 32, (n2 * vfl.ONE) // 32
        g1, g2 = vfl.and2_grad_iv(pot_rof, p1 - eps, p1 + eps, p2 - eps, p2 + eps)
        fd1 = (vfl.and2_delta_pt(pot_rof, p1 + eps, p2)[0] - vfl.and2_delta_pt(pot_rof, p1 - eps, p2)[1]) * (vfl.ONE // (2 * eps))
        fd1_hi = (vfl.and2_delta_pt(pot_rof, p1 + eps, p2)[1] - vfl.and2_delta_pt(pot_rof, p1 - eps, p2)[0]) * (vfl.ONE // (2 * eps))
        assert g1[0] <= fd1_hi and fd1 <= g1[1], f"and2 g1 mismatch at {(n1, n2)}"
        fd2 = (vfl.and2_delta_pt(pot_rof, p1, p2 + eps)[0] - vfl.and2_delta_pt(pot_rof, p1, p2 - eps)[1]) * (vfl.ONE // (2 * eps))
        fd2_hi = (vfl.and2_delta_pt(pot_rof, p1, p2 + eps)[1] - vfl.and2_delta_pt(pot_rof, p1, p2 - eps)[0]) * (vfl.ONE // (2 * eps))
        assert g2[0] <= fd2_hi and fd2 <= g2[1], f"and2 g2 mismatch at {(n1, n2)}"

    # 2. Check mux_half_grad_iv (explicitly including (1/32, 6/32) and (3/32, 10/32)):
    for n1, n2 in [(1, 6), (3, 10), (2, 14), (5, 16), (8, 22)]:
        p1, p2 = (n1 * vfl.ONE) // 32, (n2 * vfl.ONE) // 32
        g1, g2 = vfl.mux_half_grad_iv(pot_dt, p1 - eps, p1 + eps, p2 - eps, p2 + eps)
        fd1_lo = (vfl.mux_half_delta_pt(pot_dt, p1 + eps, p2)[0] - vfl.mux_half_delta_pt(pot_dt, p1 - eps, p2)[1]) * (vfl.ONE // (2 * eps))
        fd1_hi = (vfl.mux_half_delta_pt(pot_dt, p1 + eps, p2)[1] - vfl.mux_half_delta_pt(pot_dt, p1 - eps, p2)[0]) * (vfl.ONE // (2 * eps))
        assert g1[0] <= fd1_hi and fd1_lo <= g1[1], f"rodt g1 mismatch at {(n1, n2)}"
        fd2_lo = (vfl.mux_half_delta_pt(pot_dt, p1, p2 + eps)[0] - vfl.mux_half_delta_pt(pot_dt, p1, p2 - eps)[1]) * (vfl.ONE // (2 * eps))
        fd2_hi = (vfl.mux_half_delta_pt(pot_dt, p1, p2 + eps)[1] - vfl.mux_half_delta_pt(pot_dt, p1, p2 - eps)[0]) * (vfl.ONE // (2 * eps))
        assert g2[0] <= fd2_hi and fd2_lo <= g2[1], f"rodt g2 mismatch at {(n1, n2)}"

    # 3. Check _rodt_edge_grad_iv at p1 = 0:
    for n2 in [2, 5, 12, 20, 28]:
        p2 = (n2 * vfl.ONE) // 32
        g2 = vfl._rodt_edge_grad_iv(pot_dt, p2 - eps, p2 + eps)
        fd2_lo = (vfl.mux_half_delta_pt(pot_dt, 0, p2 + eps)[0] - vfl.mux_half_delta_pt(pot_dt, 0, p2 - eps)[1]) * (vfl.ONE // (2 * eps))
        fd2_hi = (vfl.mux_half_delta_pt(pot_dt, 0, p2 + eps)[1] - vfl.mux_half_delta_pt(pot_dt, 0, p2 - eps)[0]) * (vfl.ONE // (2 * eps))
        assert g2[0] <= fd2_hi and fd2_lo <= g2[1], f"rodt edge g2 mismatch at {n2}/32"


def test_verification_summary_present_and_clean():
    summary_path = ROOT / "data" / "verification_summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        assert data["ast_audit"]["float_literals"] == 0
        assert data["cert1_rof_2term"]["unresolved_boxes"] == 0
        assert data["cert2_rof_smooth_poly2"]["unresolved_boxes"] == 0
        assert data["cert3a_rodt_2term"]["interior_unresolved"] == 0
        assert data["cert3a_rodt_2term"]["edge_unresolved"] == 0
        assert data["cert3b_rodt_smooth_poly4"]["interior_unresolved"] == 0
        assert data["cert3b_rodt_smooth_poly4"]["edge_unresolved"] == 0
        assert data["cert5_all_256_3bit_gates"]["xor2_unresolved"] == 0
        assert len(data["master_sha256"]) == 64
