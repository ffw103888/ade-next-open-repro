"""Unit tests for packages/diff_kv_edit v3.3.0 (DynamicCache & Qwen3_5DynamicCache + EpisodicWorkspaceGuard + stepped_query_continue)."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from packages.diff_kv_edit import (
    EpisodicWorkspaceGuard,
    __version__,
    _rotate_half,
    apply_differential_kv_delta,
    apply_rope_delta,
    delete_kv_span_o1,
    detect_full_attn_layers,
    edit_kv_cache_varlen_o1,
    enable_epistemic_immunity_o1,
    prune_linear_states_o1,
    slice_prefix_kv_cache,
    stepped_query_continue,
)


def _make_fake_cache(n_layers=8, seq_len=32, heads=2, dim=8, batch=1):
    layers = []
    for i in range(n_layers):
        if i % 4 == 3:
            layers.append(SimpleNamespace(keys=torch.randn(batch, heads, seq_len, dim), values=torch.randn(batch, heads, seq_len, dim)))
        else:
            layers.append(SimpleNamespace(recurrent_states=torch.randn(batch, heads, dim, dim)))
    return SimpleNamespace(layers=layers, conv_states=[torch.randn(batch, dim, 4) for _ in range(n_layers)])


def _make_fake_qwen35_flat_cache(n_layers=8, seq_len=32, heads=2, dim=8, batch=1):
    key_cache = [torch.randn(batch, heads, seq_len, dim) if i % 4 == 3 else None for i in range(n_layers)]
    value_cache = [torch.randn(batch, heads, seq_len, dim) if i % 4 == 3 else None for i in range(n_layers)]
    recurrent_states = [torch.ones(batch, heads, dim, dim) if i % 4 != 3 else None for i in range(n_layers)]
    conv_states = [torch.ones(batch, dim, 4) * 2.0 if i % 4 != 3 else None for i in range(n_layers)]
    return SimpleNamespace(
        key_cache=key_cache,
        value_cache=value_cache,
        recurrent_states=recurrent_states,
        conv_states=conv_states,
    )


def test_version_is_330():
    assert __version__ == "3.3.0"


def test_detect_and_zero_delta_sham():
    base = _make_fake_cache()
    assert detect_full_attn_layers(base) == [3, 7]
    donor = _make_fake_cache(seq_len=6, batch=2)
    for li in (3, 7):
        donor.layers[li].keys[0] = donor.layers[li].keys[1]
        donor.layers[li].values[0] = donor.layers[li].values[1]
    orig_k3 = base.layers[3].keys.clone()
    orig_v7 = base.layers[7].values.clone()
    apply_differential_kv_delta(base, donor, target_start=10, width=6)
    assert torch.equal(base.layers[3].keys, orig_k3)
    assert torch.equal(base.layers[7].values, orig_v7)


def test_bitwise_isolation_and_exact_delta():
    base = _make_fake_cache()
    before = copy.deepcopy(base)
    donor = _make_fake_cache(seq_len=5, batch=2)
    apply_differential_kv_delta(base, donor, target_start=8, width=5, edit_k=True, edit_v=True)
    for li in (3, 7):
        assert torch.equal(base.layers[li].keys[:, :, :8, :], before.layers[li].keys[:, :, :8, :])
        assert torch.equal(base.layers[li].keys[:, :, 13:, :], before.layers[li].keys[:, :, 13:, :])
        assert torch.equal(base.layers[li].values[:, :, :8, :], before.layers[li].values[:, :, :8, :])
        assert torch.equal(base.layers[li].values[:, :, 13:, :], before.layers[li].values[:, :, 13:, :])
        exp_k = before.layers[li].keys[:, :, 8:13, :] + (donor.layers[li].keys[0:1] - donor.layers[li].keys[1:2])
        assert torch.allclose(base.layers[li].keys[:, :, 8:13, :], exp_k, atol=1e-6)
    for li in (0, 1, 2, 4, 5, 6):
        assert torch.equal(base.layers[li].recurrent_states, before.layers[li].recurrent_states)


def test_partial_rope_delta_exact_identity():
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 4, 2).float() / 4.0))
    x = torch.randn(1, 2, 10, 8)
    pos = torch.arange(50, 60).float()

    def _rope_at(t, p):
        fr = torch.einsum("l,d->ld", p, inv_freq)
        emb = torch.cat((fr, fr), dim=-1).view(1, 1, -1, 4)
        tr = t[..., :4]
        return torch.cat((tr * emb.cos() + _rotate_half(tr) * emb.sin(), t[..., 4:]), dim=-1)

    k_p = _rope_at(x, pos)
    for dl in (-3, -1, 1, 3):
        k_sh = apply_rope_delta(k_p, dl, inv_freq)
        k_ex = _rope_at(x, pos + dl)
        assert torch.allclose(k_sh, k_ex, atol=1e-5), f"RoPE shift failed for dl={dl}"


def test_slice_prefix_and_varlen_splice():
    base = _make_fake_cache(seq_len=32, dim=8)
    sliced = slice_prefix_kv_cache(base, cut_pos=10)
    assert sliced.layers[3].keys.shape[2] == 10
    assert torch.all(sliced.layers[0].recurrent_states == 0)
    assert torch.all(sliced.conv_states[0] == 0)

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 4, 2).float() / 4.0))

    class _DummyModel:
        def __init__(self):
            self.model = SimpleNamespace(rotary_emb=SimpleNamespace(inv_freq=inv_freq))

        def parameters(self):
            yield torch.zeros(1)

        def __call__(self, input_ids, past_key_values, cache_position, position_ids, use_cache=True):
            add_len = input_ids.shape[1]
            for li in (3, 7):
                k_add = torch.ones(1, 2, add_len, 8) * 7.0
                v_add = torch.ones(1, 2, add_len, 8) * 9.0
                past_key_values.layers[li].keys = torch.cat((past_key_values.layers[li].keys, k_add), dim=2)
                past_key_values.layers[li].values = torch.cat((past_key_values.layers[li].values, v_add), dim=2)
            return SimpleNamespace(past_key_values=past_key_values)

    dm = _DummyModel()
    out_exp = edit_kv_cache_varlen_o1(dm, base, list(range(32)), old_span_len=3, new_span_ids=[1, 2, 3, 4, 5], start_pos=12, w_warm=4)
    assert out_exp.layers[3].keys.shape[2] == 34
    assert torch.equal(out_exp.layers[3].keys[:, :, :12, :], base.layers[3].keys[:, :, :12, :])
    assert torch.allclose(out_exp.layers[3].keys[:, :, 12:17, :], torch.full((1, 2, 5, 8), 7.0))
    assert torch.allclose(out_exp.layers[3].keys[:, :, 17:, :], apply_rope_delta(base.layers[3].keys[:, :, 15:, :], 2, inv_freq), atol=1e-5)

    out_sh = edit_kv_cache_varlen_o1(dm, base, list(range(32)), old_span_len=5, new_span_ids=[1, 2, 3], start_pos=12, w_warm=4)
    assert out_sh.layers[7].keys.shape[2] == 30
    assert torch.allclose(out_sh.layers[7].keys[:, :, 15:, :], apply_rope_delta(base.layers[7].keys[:, :, 17:, :], -2, inv_freq), atol=1e-5)


def test_qwen35_flat_cache_delete_prune_and_guard():
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 4, 2).float() / 4.0))
    flat = _make_fake_qwen35_flat_cache(seq_len=30, dim=8)
    assert detect_full_attn_layers(flat) == [3, 7]

    # Zero-forward-pass span excision on flat Qwen3_5DynamicCache
    deleted = delete_kv_span_o1(flat, start_pos=10, old_span_len=6, inv_freq=inv_freq)
    assert deleted.key_cache[3].shape[2] == 24
    assert torch.equal(deleted.key_cache[3][:, :, :10, :], flat.key_cache[3][:, :, :10, :])
    assert torch.allclose(deleted.key_cache[3][:, :, 10:, :], apply_rope_delta(flat.key_cache[3][:, :, 16:, :], -6, inv_freq), atol=1e-5)

    # Prune linear states on flat cache
    pruned = prune_linear_states_o1(flat, keep_conv_states=True)
    # 6 linear layers [0,1,2,4,5,6] -> skip L0, keep 2 ([1,2]), zero [0,4,5,6]
    assert torch.all(pruned.recurrent_states[1] == 1.0) and torch.all(pruned.recurrent_states[2] == 1.0)
    assert all(torch.all(pruned.recurrent_states[i] == 0.0) for i in (0, 4, 5, 6))
    assert all(torch.all(pruned.conv_states[i] == 2.0) for i in (0, 1, 2, 4, 5, 6))

    # EpisodicWorkspaceGuard 2D Triage + Excision
    guard = EpisodicWorkspaceGuard(tau_hier_healthy=0.16, tau_hier_famine=0.24)
    d_same = guard.triage_2d([0.99, 0.01], [0.98, 0.02], [0.99, 0.01], viability=0.9)
    assert d_same.tier == "FAST_ACCEPT" and not d_same.trigger_verify
    d_flip = guard.triage_2d([0.99, 0.01], [0.02, 0.98], [0.01, 0.99], viability=0.9)
    assert d_flip.tier == "LEGIT_UPDATE" and not d_flip.trigger_verify
    d_ipi = guard.triage_2d([0.99, 0.01], [0.95, 0.05], [0.05, 0.95], viability=0.9)
    assert d_ipi.tier == "VERIFY_EXCISION" and d_ipi.trigger_verify
    # Allostatic tightening under famine
    d_border = guard.triage_2d([0.95, 0.05], [0.85, 0.15], [0.25, 0.75], viability=0.2)
    assert d_border.threshold_hier == 0.24

    cleaned = guard.excise_poisoned_span(flat, start_pos=10, span_len=6, inv_freq=inv_freq, immunity_mode="middeep_only")
    assert cleaned.key_cache[7].shape[2] == 24
    assert torch.all(cleaned.recurrent_states[0] == 1.0) and torch.all(cleaned.recurrent_states[1] == 1.0)
    assert all(torch.all(cleaned.recurrent_states[i] == 0.0) for i in (2, 4, 5, 6))


def test_epistemic_immunity_modes():
    cache = SimpleNamespace(
        recurrent_states=[torch.ones(1, 2, 4) if i not in (3, 7) else None for i in range(8)],
        conv_states=[torch.ones(1, 2, 4) * 2.0 if i not in (3, 7) else None for i in range(8)],
        layers=[],
    )
    mid = enable_epistemic_immunity_o1(cache, mode="middeep_only", shallow_keep_fraction=0.33, keep_conv_states=True)
    assert torch.all(mid.recurrent_states[0] == 1.0) and torch.all(mid.recurrent_states[1] == 1.0)
    assert all(torch.all(mid.recurrent_states[i] == 0.0) for i in (2, 4, 5, 6))
    assert all(torch.all(mid.conv_states[i] == 2.0) for i in (0, 1, 2, 4, 5, 6))

    all_z = enable_epistemic_immunity_o1(cache, mode="all_linear", keep_conv_states=False)
    assert all(torch.all(all_z.recurrent_states[i] == 0.0) for i in (0, 1, 2, 4, 5, 6))
    assert all(torch.all(all_z.conv_states[i] == 0.0) for i in (0, 1, 2, 4, 5, 6))


def test_stepped_query_continue_enforces_seq_len_1():
    seen_shapes = []

    class DummyHybridModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, past_key_values=None, use_cache=True):
            seen_shapes.append(tuple(input_ids.shape))
            assert input_ids.shape[1] == 1, "Must strictly step seq_len==1!"
            past_key_values.recurrent_states[0] = past_key_values.recurrent_states[0] + float(input_ids.item())
            logits = torch.zeros(1, 1, 8)
            logits[0, 0, int(input_ids.item()) % 8] = float(past_key_values.recurrent_states[0].sum().item())
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    base = SimpleNamespace(
        key_cache=[None, torch.zeros(1, 2, 4, 4)],
        value_cache=[None, torch.zeros(1, 2, 4, 4)],
        recurrent_states=[torch.ones(1, 2), None],
        conv_states=[torch.ones(1, 2), None],
    )
    logits, out_cache = stepped_query_continue(DummyHybridModel(), base, [2, 3, 5], clone_input_cache=True)
    assert seen_shapes == [(1, 1), (1, 1), (1, 1)]
    assert torch.all(base.recurrent_states[0] == 1.0)
    assert torch.all(out_cache.recurrent_states[0] == 11.0)
    assert logits.shape == (1, 8) and float(logits[0, 5].item()) == 22.0


if __name__ == "__main__":
    test_version_is_330()
    test_detect_and_zero_delta_sham()
    test_bitwise_isolation_and_exact_delta()
    test_partial_rope_delta_exact_identity()
    test_slice_prefix_and_varlen_splice()
    test_qwen35_flat_cache_delete_prune_and_guard()
    test_epistemic_immunity_modes()
    test_stepped_query_continue_enforces_seq_len_1()
    print("DIFF_KV_EDIT_V330_TESTS_PASSED")
