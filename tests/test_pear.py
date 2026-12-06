"""
Unit & GPU integration tests for NEXUS v2 (Phase 0 + Phase 1).
Run with: pytest -o addopts="" tests/test_pear.py -v
"""

from __future__ import annotations

import random

import pytest
import torch

from pear import (
    PAD_TOKEN,
    DeltaTitansMemory,
    GridTransform,
    HippocampalTaskBank,
    ModelEMA,
    NEXUSv2,
    NEXUSv2Config,
    ProceduralARCGenerator,
    RotaryEmbedding2D,
    TopologyEngram2D,
    airv_vote,
    build_muon_optimizer,
    build_ttt_optimizer,
    decode_grid,
    encode_grid,
    evaluate_tasks,
    make_loss_weights,
    sinkhorn_knopp,
)


def test_grid_codec_round_trip():
    grids = [
        [[0]],  # 1x1 all black
        [[0, 0, 0], [0, 0, 0]],  # 2x3 all black
        [[1, 2, 3, 4, 5], [6, 7, 8, 9, 0], [0, 1, 2, 0, 9]],  # 3x5
        [[(r + c) % 10 for c in range(30)] for r in range(30)],  # 30x30 full
    ]
    for g in grids:
        enc = encode_grid(g)
        assert enc.shape == (30, 30)
        dec = decode_grid(enc)
        assert dec == g

        lw = make_loss_weights(len(g), len(g[0]))
        assert lw.shape == (30, 30)
        assert torch.all(lw[: len(g), : len(g[0])] == 1.0)


def test_d4_and_color_perm_invertibility():
    rect = [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [0, 2, 4, 6, 8],
    ]
    perm = (0, 9, 8, 7, 6, 5, 4, 3, 2, 1)
    for d4_id in range(8):
        for p in (None, perm):
            tfm = GridTransform(d4_id=d4_id, color_perm=p)
            aug = tfm.apply(rect)
            rec = tfm.inverse(aug)
            assert rec == rect, f"Failed invertibility for d4={d4_id}, perm={p}"


def test_grid_transform_inverse_tensor_matches_grid_inverse():
    rect = [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [0, 2, 4, 6, 8],
    ]
    perm = (0, 9, 8, 7, 6, 5, 4, 3, 2, 1)
    for d4_id in range(8):
        for p in (None, perm):
            tfm = GridTransform(d4_id=d4_id, color_perm=p)
            aug = torch.tensor(tfm.apply(rect), dtype=torch.long)
            oh = torch.nn.functional.one_hot(aug, num_classes=10).float()
            rec_tensor = tfm.inverse_tensor(oh)
            assert rec_tensor.argmax(dim=-1).tolist() == rect, f"Failed inverse_tensor for d4={d4_id}, perm={p}"


def test_topology_engram_color_permutation_invariance():
    engram = TopologyEngram2D(d_model=32)
    engram.eval()
    g = torch.tensor([
        [0, 1, 1, 2, PAD_TOKEN],
        [0, 1, 3, 2, PAD_TOKEN],
        [4, 4, 3, 0, PAD_TOKEN],
        [PAD_TOKEN, PAD_TOKEN, PAD_TOKEN, PAD_TOKEN, PAD_TOKEN],
    ], dtype=torch.long).unsqueeze(0)

    # Permute foreground colors 1..9 while preserving 0 and PAD_TOKEN
    perm_map = {0: 0, 1: 7, 2: 5, 3: 9, 4: 2, 5: 1, 6: 3, 7: 4, 8: 6, 9: 8, PAD_TOKEN: PAD_TOKEN}
    g_perm = g.clone()
    for src, dst in perm_map.items():
        g_perm[g == src] = dst

    topo1, struct1 = engram.compute_codes(g)
    topo2, struct2 = engram.compute_codes(g_perm)
    assert torch.equal(topo1, topo2)
    assert torch.equal(struct1, struct2)

    out1 = engram(g)
    out2 = engram(g_perm)
    assert torch.allclose(out1, out2, atol=1e-6)


def test_sinkhorn_knopp_doubly_stochastic():
    torch.manual_seed(0)
    logits = torch.randn(4, 4) * 3.0
    p = sinkhorn_knopp(logits, n_iters=20)
    assert torch.all(p >= 0)
    assert torch.allclose(p.sum(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(p.sum(dim=-2), torch.ones(4), atol=1e-4)


@pytest.mark.parametrize("use_mhc", [True, False])
@pytest.mark.parametrize("use_engram", [True, False])
@pytest.mark.parametrize("use_act", [True, False])
def test_nexus_v2_forward_backward_cuda_bf16(use_mhc: bool, use_engram: bool, use_act: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    cfg = NEXUSv2Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_latent_steps=2,
        n_sup_steps=3,
        n_puzzle_tokens=4,
        num_tasks=32,
        use_mhc=use_mhc,
        mhc_streams=4,
        use_topology_engram=use_engram,
        use_act_halting=use_act,
    )
    model = NEXUSv2(cfg).to(device)

    inp = torch.randint(0, 11, (2, 30, 30), device=device)
    tgt = torch.randint(0, 11, (2, 30, 30), device=device)
    lw = torch.ones((2, 30, 30), device=device)
    tids = torch.tensor([0, 1], device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model(inp, task_ids=tids, target_grid=tgt, loss_weights=lw)
        loss = out["loss"]

    assert torch.isfinite(loss)
    loss.backward()

    has_grad = False
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            if p.grad.abs().sum() > 0:
                has_grad = True
    assert has_grad


def test_muon_optimizer_and_ema_step():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = NEXUSv2Config(d_model=64, n_layers=2, n_heads=4, d_ff=128, n_latent_steps=2, n_sup_steps=2)
    model = NEXUSv2(cfg).to(device)
    opt = build_muon_optimizer(model, muon_lr=0.01, adam_lr=5e-4)
    ema = ModelEMA(model, decay=0.99)

    inp = torch.randint(0, 11, (2, 30, 30), device=device)
    tgt = torch.randint(0, 11, (2, 30, 30), device=device)
    tids = torch.tensor([0, 1], device=device)

    out = model(inp, task_ids=tids, target_grid=tgt)
    out["loss"].backward()
    opt.step()
    ema.update(model)

    for name, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight after Muon step in {name}"

    with ema.apply_to(model):
        for p in model.parameters():
            assert torch.isfinite(p).all()


def test_procedural_arc_generator_all_families():
    gen = ProceduralARCGenerator(seed=123)
    assert gen.num_families >= 24
    for fam_idx in range(gen.num_families):
        for _ in range(25):
            task, name = gen.sample_task(fam_idx)
            assert len(task["train"]) >= 3, f"{name} has too few train pairs"
            assert len(task["test"]) >= 1, f"{name} has no test pair"
            for pair in task["train"] + task["test"]:
                for key in ("input", "output"):
                    g = pair[key]
                    assert 1 <= len(g) <= 30, f"{name} invalid H={len(g)}"
                    assert 1 <= len(g[0]) <= 30, f"{name} invalid W={len(g[0])}"
                    assert all(0 <= v <= 9 for row in g for v in row), f"{name} invalid color"


def test_evaluator_zero_leakage_and_multi_test_pass_at_k():
    tasks = {
        "t1": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [
                {"input": [[3]], "output": [[9]]},
                {"input": [[4]], "output": [[8]]},
            ],
        },
        "t2": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[5]], "output": [[7]]}],
        },
    }

    def fake_predict(train_ex, test_in):
        # Verify test_output is never exposed in arguments
        assert isinstance(train_ex, list)
        val = test_in[0][0]
        if val == 3:
            return [([[9]], 1.0), ([[0]], 0.5)]  # pass@1 & pass@2
        if val == 4:
            return [([[0]], 1.0), ([[8]], 0.5)]  # fail@1, pass@2
        return [([[1]], 1.0), ([[2]], 0.5)]      # fail both

    rep = evaluate_tasks(tasks, predict_fn=fake_predict, k=2)
    assert rep["n_tasks"] == 2
    assert rep["n_pairs"] == 3
    assert pytest.approx(rep["pair_pass_at_1"]) == 1 / 3
    assert pytest.approx(rep["pair_pass_at_2"]) == 2 / 3
    assert pytest.approx(rep["task_pass_at_1"]) == 0.0
    assert pytest.approx(rep["task_pass_at_2"]) == 0.5

    voted = airv_vote([([[1]], -1.0), ([[2]], -0.1), ([[2]], -0.2)], k=2, mode="poe")
    assert voted[0] == [[2]]
    assert voted[1] == [[1]]


def test_per_step_deep_supervision_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    cfg = NEXUSv2Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_latent_steps=4,
        n_latent_grad_steps=1,
        n_sup_steps=4,
    )
    model = NEXUSv2(cfg).to(device)
    inp = torch.randint(0, 11, (2, 30, 30), device=device)
    tgt = torch.randint(0, 11, (2, 30, 30), device=device)
    tids = torch.tensor([0, 1], device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        y, z_grid = model.init_carry(2, 30, 30, device)

    for s in range(cfg.n_sup_steps):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            step_out, y, z_grid = model.forward_step(inp, y, z_grid, task_ids=tids, target_grid=tgt)
            loss_s = step_out["loss"] / cfg.n_sup_steps
        assert torch.isfinite(loss_s)
        loss_s.backward()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_delta_titans_memory_and_task_bank():
    torch.manual_seed(7)
    mem = DeltaTitansMemory(d_model=64, n_puzzle_tokens=4, d_k=32, d_v=32)
    d_in = torch.randint(0, 11, (2, 5, 30, 30))
    d_out = torch.randint(0, 11, (2, 5, 30, 30))
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0]])

    rule_1, sig_1, surp_1 = mem(d_in, d_out, demo_mask=mask)
    assert rule_1.shape == (2, 4, 64)
    assert sig_1.shape == (2, 4 * 32)
    assert torch.isfinite(surp_1)

    # Masked-out demos must not affect the inferred rule
    d_in_alt = d_in.clone()
    d_out_alt = d_out.clone()
    d_in_alt[0, 3:] = torch.randint(0, 11, (2, 30, 30))
    d_out_alt[1, 2:] = torch.randint(0, 11, (3, 30, 30))
    rule_2, sig_2, _ = mem(d_in_alt, d_out_alt, demo_mask=mask)
    assert torch.allclose(rule_1, rule_2, atol=1e-5)
    assert torch.allclose(sig_1, sig_2, atol=1e-5)

    rule_1.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in mem.parameters())

    # HippocampalTaskBank store, retrieve, and state_dict persistence
    bank = HippocampalTaskBank(sig_dim=mem.signature_dim, n_puzzle_tokens=4, d_model=64, capacity=16)
    empty_ret = bank.retrieve(sig_1)
    assert torch.all(empty_ret == 0)

    bank.store(sig_1.detach(), rule_1.detach())
    hit = bank.retrieve(sig_1, top_k=1, min_sim=0.9)
    assert torch.allclose(hit[0], rule_1[0].detach(), atol=1e-4)

    bank2 = HippocampalTaskBank(sig_dim=mem.signature_dim, n_puzzle_tokens=4, d_model=64, capacity=16)
    bank2.load_state_dict(bank.state_dict())
    hit2 = bank2.retrieve(sig_1, top_k=1, min_sim=0.9)
    assert torch.allclose(hit, hit2, atol=1e-5)


def test_five_pillars_fwd_inv_and_closed_loop_cuda_bf16():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    cfg = NEXUSv2Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_latent_steps=2,
        n_latent_grad_steps=1,
        n_sup_steps=3,
        n_puzzle_tokens=4,
        delta_mem_dim=32,
        use_mhc=True,
        use_topology_engram=True,
        use_delta_memory=True,
        use_act_halting=True,
        use_bidirectional=True,
    )
    model = NEXUSv2(cfg).to(device)
    inp = torch.randint(0, 11, (2, 30, 30), device=device)
    tgt = torch.randint(0, 11, (2, 30, 30), device=device)
    d_in = torch.randint(0, 11, (2, 3, 30, 30), device=device)
    d_out = torch.randint(0, 11, (2, 3, 30, 30), device=device)
    d_mask = torch.ones((2, 3), device=device)

    # 1. Training FWD + INV with Delta-Titans
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        y, z = model.init_carry(2, 30, 30, device)
        rule, _, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask)
        fwd_out, y, z = model.forward_step(inp, y, z, puzzle_embeds=rule, target_grid=tgt, direction=0)
    fwd_out["loss"].backward()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        y_i, z_i = model.init_carry(2, 30, 30, device)
        rule_i, _, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask)
        inv_out, _, _ = model.forward_step(tgt, y_i, z_i, puzzle_embeds=rule_i, target_grid=inp, direction=1)
    inv_out["loss"].backward()

    assert model.delta_memory is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.delta_memory.parameters())

    # 2. Closed-Loop Bidirectional inference (Pilier 5)
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            cl_out = model.forward_closed_loop(
                inp,
                demo_inputs=d_in,
                demo_outputs=d_out,
                demo_mask=d_mask,
                n_fwd_steps_1=2,
                n_inv_steps=2,
                n_fwd_steps_2=2,
            )
    assert cl_out["logits"].shape == (2, 30, 30, 11)
    assert cl_out["logits_inv"].shape == (2, 30, 30, 11)
    assert cl_out["cycle_ll"].shape == (2,)
    assert cl_out["halt_prob"].shape == (2,)
    assert cl_out["steps_used"] >= 2
    assert torch.isfinite(cl_out["cycle_ll"]).all()
    assert torch.isfinite(cl_out["halt_prob"]).all()


@pytest.mark.parametrize("opt_type", ["muon", "adamw"])
def test_muon_ttt_optimizer_modes(opt_type: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = NEXUSv2Config(d_model=64, n_layers=2, n_heads=4, d_ff=128, n_latent_steps=2, n_sup_steps=2)
    model = NEXUSv2(cfg).to(device)
    puzzle_param = torch.nn.Parameter(torch.zeros(1, cfg.n_puzzle_tokens, cfg.d_model, device=device))

    opt = build_ttt_optimizer(model, [puzzle_param], optimizer_type=opt_type)
    inp = torch.randint(0, 11, (2, 30, 30), device=device)
    tgt = torch.randint(0, 11, (2, 30, 30), device=device)
    y, z = model.init_carry(2, 30, 30, device)
    step_out, _, _ = model.forward_step(inp, y, z, puzzle_embeds=puzzle_param[0], target_grid=tgt)
    step_out["loss"].backward()
    opt.step()

    assert torch.isfinite(puzzle_param).all()
    assert puzzle_param.abs().sum() > 0


def test_forward_closed_loop_act_halting():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    cfg = NEXUSv2Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_latent_steps=2,
        n_sup_steps=4,
        use_act_halting=True,
        use_bidirectional=True,
    )
    model = NEXUSv2(cfg).to(device)
    model.eval()
    inp = torch.randint(0, 11, (1, 30, 30), device=device)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            # Force early stop after 2 steps with threshold=0.0
            out_early = model.forward_closed_loop(
                inp, n_fwd_steps_1=4, n_inv_steps=2, n_fwd_steps_2=4, act_threshold=0.0
            )
            out_full = model.forward_closed_loop(
                inp, n_fwd_steps_1=3, n_inv_steps=2, n_fwd_steps_2=3, act_threshold=None
            )
    assert out_early["steps_used"] == 2
    assert out_full["steps_used"] == 6
    assert torch.isfinite(out_early["halt_prob"]).all()


def test_delta_titans_directional_sensitivity():
    torch.manual_seed(0)
    mem = DeltaTitansMemory(d_model=64, n_puzzle_tokens=4, d_k=64, d_v=64)
    mem.eval()

    # Asymmetric 6x6 L-shaped object
    inp = [[0] * 6 for _ in range(6)]
    inp[1][1] = 2
    inp[2][1] = 2
    inp[2][2] = 3

    # Gravity DOWN vs UP vs LEFT
    out_down = [[0] * 6 for _ in range(6)]
    out_down[4][1] = 2
    out_down[5][1] = 2
    out_down[5][2] = 3

    out_up = [[0] * 6 for _ in range(6)]
    out_up[0][1] = 2
    out_up[1][1] = 2
    out_up[0][2] = 3

    out_left = [[0] * 6 for _ in range(6)]
    out_left[1][0] = 2
    out_left[2][0] = 2
    out_left[2][1] = 3

    # Rot90 vs Rot270 vs FlipH
    out_rot90 = GridTransform(1).apply(inp)
    out_rot270 = GridTransform(3).apply(inp)
    out_fliph = GridTransform(4).apply(inp)

    in_t = encode_grid(inp).unsqueeze(0).unsqueeze(0)  # [1, 1, 30, 30]
    rules = {}
    for name, out_g in [
        ("down", out_down),
        ("up", out_up),
        ("left", out_left),
        ("rot90", out_rot90),
        ("rot270", out_rot270),
        ("fliph", out_fliph),
    ]:
        out_t = encode_grid(out_g).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            r_tok, _, _ = mem(in_t, out_t)
        rules[name] = r_tok.squeeze(0)

    def rel_dist(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm().item() / (a.norm().item() + 1e-6))

    assert rel_dist(rules["down"], rules["up"]) > 0.1
    assert rel_dist(rules["down"], rules["left"]) > 0.1
    assert rel_dist(rules["rot90"], rules["rot270"]) > 0.1
    assert rel_dist(rules["rot90"], rules["fliph"]) > 0.03


def test_dynamic_canvas_rope_and_changed_weight():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rope = RotaryEmbedding2D(head_dim=32, max_grid_size=30, hybrid_nope=True).to(device)

    # Top-left 14x14 slice of 30x30 RoPE must match explicit grid_hw=(14, 14) RoPE exactly
    q30 = torch.randn(1, 4, 30, 30, 32, device=device)
    k30 = torch.randn(1, 4, 30, 30, 32, device=device)
    q30_rot, k30_rot = rope.apply(q30.flatten(2, 3), k30.flatten(2, 3), n_prefix=0, grid_hw=(30, 30))
    q14_rot, k14_rot = rope.apply(q30[:, :, :14, :14].flatten(2, 3), k30[:, :, :14, :14].flatten(2, 3), n_prefix=0, grid_hw=(14, 14))
    assert torch.allclose(q30_rot.view(1, 4, 30, 30, 32)[:, :, :14, :14], q14_rot.view(1, 4, 14, 14, 32), atol=1e-5)
    assert torch.allclose(k30_rot.view(1, 4, 30, 30, 32)[:, :, :14, :14], k14_rot.view(1, 4, 14, 14, 32), atol=1e-5)

    # Verify NEXUSv2 forward/backward across dynamic canvas sizes 14x14, 22x22, 30x30
    cfg = NEXUSv2Config(d_model=64, n_layers=2, n_heads=4, d_ff=128, n_latent_steps=2, n_sup_steps=2)
    model = NEXUSv2(cfg).to(device)
    for sz in (14, 22, 30):
        inp = torch.randint(0, 11, (2, sz, sz), device=device)
        tgt = torch.randint(0, 11, (2, sz, sz), device=device)
        lw = make_loss_weights(4, 5, max_size=sz, input_grid=inp[0], target_grid=tgt[0], changed_weight=2.0)
        assert lw.shape == (sz, sz)
        # Verify changed_weight=2.0 only boosts active cells where tgt != inp
        for r in range(4):
            for c in range(5):
                expected = 2.0 if tgt[0, r, c] != inp[0, r, c] else 1.0
                assert float(lw[r, c].item()) == pytest.approx(expected)
        y, z = model.init_carry(2, sz, sz, device)
        out, _, _ = model.forward_step(
            inp,
            y,
            z,
            target_grid=tgt,
            loss_weights=lw.to(device).unsqueeze(0).expand(2, sz, sz),
        )
        assert torch.isfinite(out["loss"])
        out["loss"].backward()


def test_v25_demo_xattn_fno_axial_nca_cuda_bf16():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    cfg = NEXUSv2Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_latent_steps=2,
        n_sup_steps=2,
        use_demo_xattn=True,
        use_spectral_fno=True,
        use_axial_nca=True,
    )
    model = NEXUSv2(cfg).to(device)
    for sz in (14, 22):
        inp = torch.randint(0, 11, (2, sz, sz), device=device)
        tgt = torch.randint(0, 11, (2, sz, sz), device=device)
        d_in = torch.randint(0, 11, (2, 3, sz, sz), device=device)
        d_out = torch.randint(0, 11, (2, 3, sz, sz), device=device)
        d_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            rule, _, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask)
            demo_kv, demo_km = model.encode_demo_spatial(d_in, d_out, demo_mask=d_mask)
            y, z = model.init_carry(2, sz, sz, device)
            out, _, _ = model.forward_step(
                inp, y, z, puzzle_embeds=rule, target_grid=tgt, demo_kv=demo_kv, demo_key_mask=demo_km
            )
            loss = out["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        model.zero_grad(set_to_none=True)

        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                cl = model.forward_closed_loop(inp, demo_inputs=d_in, demo_outputs=d_out, demo_mask=d_mask)
        assert cl["logits"].shape == (2, sz, sz, 11)
        assert torch.isfinite(cl["logits"]).all()
        model.train()


def test_varc_canvas_translation_roundtrip_and_coord_equivariance():
    grid = [[1, 2, 3], [4, 0, 5], [6, 7, 8], [9, 1, 2]]
    enc_0 = encode_grid(grid, max_size=14, offset_r=0, offset_c=0)
    enc_s = encode_grid(grid, max_size=14, offset_r=5, offset_c=7)
    assert decode_grid(enc_0, allow_offset=False) == grid
    assert decode_grid(enc_s, allow_offset=True) == grid

    lw = make_loss_weights(4, 3, max_size=14, offset_r=5, offset_c=7, border_weight=0.5)
    assert float(lw[5, 7].item()) == pytest.approx(1.0)
    assert float(lw[4, 7].item()) == pytest.approx(0.5)  # top border
    assert float(lw[9, 7].item()) == pytest.approx(0.5)  # bottom border
    assert float(lw[5, 6].item()) == pytest.approx(0.5)  # left border
    assert float(lw[5, 10].item()) == pytest.approx(0.5) # right border

    # Active-cell 4-edge coordinates must be strictly translation-equivariant
    cfg = NEXUSv2Config(d_model=64, n_layers=1, n_heads=4, d_ff=128)
    model = NEXUSv2(cfg).eval()
    with torch.no_grad():
        c0 = model._compute_input_coord_emb(enc_0.unsqueeze(0), torch.float32).view(14, 14, 64)
        cs = model._compute_input_coord_emb(enc_s.unsqueeze(0), torch.float32).view(14, 14, 64)
    assert torch.allclose(c0[0:4, 0:3], cs[5:9, 7:10], atol=1e-5)


def test_load_barc_datasets_zero_leakage(tmp_path):
    import json
    from pear import load_barc_datasets

    barc_dir = tmp_path / "extra" / "barc"
    barc_dir.mkdir(parents=True)
    eval_task = {
        "train": [{"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]}],
        "test": [{"input": [[5, 6], [7, 8]], "output": [[8, 7], [6, 5]]}],
    }
    leaked_line = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]},
            {"input": [[0, 1], [1, 0]], "output": [[1, 0], [0, 1]]},
        ],
        "test": [{"input": [[2, 2], [3, 3]], "output": [[3, 3], [2, 2]]}],
    }
    clean_line = {
        "examples": [
            [[[0, 1], [0, 0]], [[1, 0], [0, 0]]],
            [[[0, 2], [0, 0]], [[2, 0], [0, 0]]],
            [[[0, 3], [0, 0]], [[3, 0], [0, 0]]],
        ]
    }
    with open(barc_dir / "sample.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(leaked_line) + "\n")
        f.write(json.dumps(clean_line) + "\n")

    loaded = load_barc_datasets(tmp_path, eval_exclude_tasks={"eval_001": eval_task}, max_tasks=10)
    assert len(loaded) == 1
    assert len(loaded[0]["train"]) == 2 and len(loaded[0]["test"]) == 1


def test_nexus_symbolic_engine_zero_leak():
    from pear import extract_objects, symbolic_solve

    # 1. Object extraction & enclosed hole count
    hollow = [
        [0, 0, 0, 0, 0],
        [0, 2, 2, 2, 0],
        [0, 2, 0, 2, 0],
        [0, 2, 2, 2, 0],
        [0, 0, 0, 0, 0],
    ]
    objs = extract_objects(hollow, bg=0)
    assert len(objs) == 1 and objs[0].n_holes == 1 and objs[0].area == 8

    # 2. Synthesize hollow-hole fill (zero leakage)
    hollow_filled = [
        [0, 0, 0, 0, 0],
        [0, 2, 2, 2, 0],
        [0, 2, 5, 2, 0],
        [0, 2, 2, 2, 0],
        [0, 0, 0, 0, 0],
    ]
    test_hollow = [
        [0, 3, 3, 3, 3],
        [0, 3, 0, 0, 3],
        [0, 3, 3, 3, 3],
        [0, 0, 0, 0, 0],
    ]
    expected_test = [
        [0, 3, 3, 3, 3],
        [0, 3, 5, 5, 3],
        [0, 3, 3, 3, 3],
        [0, 0, 0, 0, 0],
    ]
    cands = symbolic_solve([{"input": hollow, "output": hollow_filled}], test_hollow, max_candidates=2)
    assert len(cands) >= 1 and cands[0][0] == expected_test

    # 3. Synthesize 2-step composition: crop_nonzero -> rot90
    in1 = [[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 4, 0], [0, 0, 0, 0]]
    out1 = [[3, 1], [4, 2]]
    in2 = [[0, 0, 0], [5, 6, 0], [7, 8, 0]]
    out2 = [[7, 5], [8, 6]]
    cands2 = symbolic_solve([{"input": in1, "output": out1}], in2, max_candidates=2)
    assert len(cands2) >= 1 and cands2[0][0] == out2

    # 4. Run-length grid compression (v2 primitive)
    c_in1 = [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4]]
    c_out1 = [[1, 2], [3, 4]]
    c_in2 = [[5, 5, 5, 6], [7, 7, 7, 8], [7, 7, 7, 8]]
    c_out2 = [[5, 6], [7, 8]]
    cands3 = symbolic_solve([{"input": c_in1, "output": c_out1}], c_in2, max_candidates=2)
    assert len(cands3) >= 1 and cands3[0][0] == c_out2


def test_decode_grid_with_box_and_multi_model_pixel_poe() -> None:
    """Verify exact shifted bbox decoding and multi-model Pixel-PoE fusion."""
    from pear import decode_grid_with_box
    from examples.train_local import _finalize_ensemble_predictions

    # 1. decode_grid_with_box recovers exact translated rectangle
    g = [[1, 2, 3], [4, 5, 6]]
    enc = encode_grid(g, max_size=14, offset_r=5, offset_c=4)
    dec, box = decode_grid_with_box(enc, allow_offset=True)
    assert dec == g
    assert box == (5, 4, 7, 7)

    # 2. Multi-model Pixel-PoE solves a 2x2 grid where Model A errs at (0,0) and Model B errs at (1,1)
    true_grid = [[1, 2], [3, 4]]
    # Model A: slight error on (0,0) (prefers 9 weakly over 1), strong & right on (0,1),(1,0),(1,1)
    lp_a = torch.full((2, 2, 10), -5.0)
    lp_a[0, 0, 9] = -0.6; lp_a[0, 0, 1] = -0.8
    lp_a[0, 1, 2] = -0.05
    lp_a[1, 0, 3] = -0.05
    lp_a[1, 1, 4] = -0.05
    # Model B: strong & right on (0,0),(0,1),(1,0), slight error on (1,1) (prefers 8 weakly over 4)
    lp_b = torch.full((2, 2, 10), -5.0)
    lp_b[0, 0, 1] = -0.05
    lp_b[0, 1, 2] = -0.05
    lp_b[1, 0, 3] = -0.05
    lp_b[1, 1, 8] = -0.6; lp_b[1, 1, 4] = -0.8

    out_a = ([([[9, 2], [3, 4]], -0.2)], [((2, 2), lp_a, -0.2)], [])
    out_b = ([([[1, 2], [3, 8]], -0.25)], [((2, 2), lp_b, -0.25)], [])
    preds = _finalize_ensemble_predictions([out_a, out_b], voting="poe")
    pred_grids = [g_p for g_p, _ in preds]
    # Pass@2 includes the Pixel-PoE fused grid [[1,2],[3,4]] that NEITHER model got alone!
    assert true_grid in pred_grids


def test_nexus_unet2d_cuda_bf16() -> None:
    """Verify Moteur 2 NEXUSUNet2D forward, backward, closed-loop, and multi-canvas support."""
    from pear import VOCAB_SIZE, NEXUSUNet2D, build_nexus_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = NEXUSv2Config(arch="unet2d", d_model=128, n_layers=2, n_heads=4, d_ff=256, use_demo_xattn=True)
    model = build_nexus_model(cfg).to(device)
    assert isinstance(model, NEXUSUNet2D)

    use_amp = device.type == "cuda"
    for sz in (14, 22):
        inp = torch.randint(0, 10, (2, sz, sz), device=device)
        tgt = torch.randint(0, 10, (2, sz, sz), device=device)
        d_in = torch.randint(0, 10, (2, 3, sz, sz), device=device)
        d_out = torch.randint(0, 10, (2, 3, sz, sz), device=device)
        d_mask = torch.ones(2, 3, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            y, z = model.init_carry(2, sz, sz, device)
            rule, _, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask)
            kv, km = model.encode_demo_spatial(d_in, d_out, demo_mask=d_mask)
            out, y, z = model.forward_step(
                inp, y, z, puzzle_embeds=rule, target_grid=tgt, demo_kv=kv, demo_key_mask=km
            )
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        model.zero_grad()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            cl = model.forward_closed_loop(inp, demo_inputs=d_in, demo_outputs=d_out, demo_mask=d_mask)
        assert cl["logits"].shape == (2, sz, sz, VOCAB_SIZE)
        assert cl["cycle_ll"].shape == (2,)


def test_weighted_pixel_poe_and_resumable_symbolic_eval(tmp_path) -> None:
    """Verify --model-weights ordering in Pixel-PoE and exact --resume-eval persistence."""
    import argparse
    from pathlib import Path
    from examples.train_local import _finalize_ensemble_predictions, run_eval

    # 1. Weighted Pixel-PoE favors high-weight model when models disagree strongly
    g_strong = [[1, 1], [1, 1]]
    g_weak = [[2, 2], [2, 2]]
    lp_s = torch.full((2, 2, 10), -5.0); lp_s[:, :, 1] = -0.05
    lp_w = torch.full((2, 2, 10), -5.0); lp_w[:, :, 2] = -0.05
    out_s = ([(g_strong, -0.1)], [((2, 2), lp_s, -0.1)], [])
    out_w = ([(g_weak, -0.1)], [((2, 2), lp_w, -0.1)], [])
    preds = _finalize_ensemble_predictions([out_s, out_w], voting="poe", model_weights=[1.0, 0.3])
    assert preds[0][0] == g_strong
    assert len(preds) == 2 and preds[1][0] == g_weak

    # 2. --resume-eval persists eval_progress.json and resumes cleanly
    data_dir = Path("arc_data")
    if (data_dir / "data" / "evaluation").exists():
        args = argparse.Namespace(
            data_dir=str(data_dir),
            split="evaluation",
            max_tasks=3,
            seed=42,
            output_dir=str(tmp_path),
            symbolic_only=True,
            use_symbolic=True,
            voting="poe",
            ema_decay=0.999,
            model_weights=None,
            resume_eval=True,
        )
        rep1 = run_eval(args, [], torch.device("cpu"))
        assert (tmp_path / "eval_progress.json").exists()
        assert rep1["n_tasks"] == 3
        rep2 = run_eval(args, [], torch.device("cpu"))
        assert rep2 == rep1
