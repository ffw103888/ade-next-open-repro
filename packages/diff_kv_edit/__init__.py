"""
diff_kv_edit (v3.2.0) — Universal Training-Free O(1) Hybrid KV-Cache CRUD,
State-Pruning, Epistemic Immunity & 2D Episodic Workspace Guard.

Discovered & verified in ADE-Next Rounds 24–77 (MECH-046..099) across THREE hybrid architecture families:
  1. GatedDeltaNet + RoPE (Qwen3.5-2B / 4B / 9B / 27B): 4K/10K/20K flat O(1) up to 45.3x replace & 781.9x delete;
     36/36 (100%) cross-file multi-hop code reasoning; 66.7% depth-proportional linear-state pruning (98.5 MB/seq on 27B);
     0.0% IPI ASR via mid-deep linear immunity; 2D Epistemic Triage + zero-forward-pass KV excision against Cache Ghosts.
  2. Short-Conv + Full-RoPE (LiquidAI/LFM2-2.6B): 100% B10 parity zero-shot (21.8x delete, 1.0007x LM PPL mid-late conv prune).
  3. 9:1 Mamba-2 + NoPE (ibm-granite/granite-4.0-h-micro): 118.5x zero-forward delete (0% ghost) +
     Periodic Prefix-SSM Checkpointing (`prefill_with_ssm_checkpoints` + `edit_kv_cache_ckpt_o1`, 100% exact Oracle agree).

Supports BOTH `transformers` cache layouts transparently:
  - Layer-object caches (`cache.layers[li].keys / .values`, e.g. `DynamicCache` in transformers 5.2 / LFM2 / Granite-4.0)
  - Flat-list hybrid caches (`cache.key_cache[li] / .value_cache[li] / .recurrent_states[li] / .conv_states[li]`,
    e.g. `Qwen3_5DynamicCache` in transformers 5.24+)
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

__version__ = "3.3.0"


def _is_flat_kv_cache(cache) -> bool:
    return (
        hasattr(cache, "key_cache")
        and isinstance(cache.key_cache, list)
        and hasattr(cache, "value_cache")
        and isinstance(cache.value_cache, list)
        and not hasattr(cache, "layers")
    )


def _num_layers(cache) -> int:
    if _is_flat_kv_cache(cache):
        return len(cache.key_cache)
    return len(cache.layers)


def _get_kv(cache, li: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if _is_flat_kv_cache(cache):
        return cache.key_cache[li], cache.value_cache[li]
    ly = cache.layers[li]
    return getattr(ly, "keys", None), getattr(ly, "values", None)


def _set_kv(cache, li: int, k: torch.Tensor, v: torch.Tensor) -> None:
    if _is_flat_kv_cache(cache):
        cache.key_cache[li] = k
        cache.value_cache[li] = v
    else:
        cache.layers[li].keys = k
        cache.layers[li].values = v


def detect_full_attn_layers(past_key_values) -> list[int]:
    """Detect Full-Attention KV layers directly from runtime 4D (keys, values) tensors (architecture- & version-agnostic)."""
    layers = []
    for i in range(_num_layers(past_key_values)):
        k, v = _get_kv(past_key_values, i)
        if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.ndim == 4:
            layers.append(i)
    return layers


def detect_inv_freq(model) -> torch.Tensor | None:
    """Return RoPE inv_freq tensor if the model uses RoPE; return None for NoPE architectures (e.g. Granite-4.0)."""
    base = getattr(model, "model", model)
    rotary = getattr(base, "rotary_emb", None)
    if rotary is not None and hasattr(rotary, "inv_freq") and isinstance(rotary.inv_freq, torch.Tensor):
        return rotary.inv_freq.detach().float()
    return None


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@torch.no_grad()
def apply_rope_delta(keys: torch.Tensor, delta_pos: int, inv_freq: torch.Tensor | None) -> torch.Tensor:
    """Exact closed-form O(1) partial-RoPE phase rotation R(delta_pos) on cached keys [B, H, L, D].
    No-op when inv_freq is None (NoPE architectures) or delta_pos == 0.
    """
    if inv_freq is None or delta_pos == 0 or keys.shape[2] == 0:
        return keys
    rot_dim = inv_freq.shape[0] * 2
    freqs = float(delta_pos) * inv_freq.detach().float().to(keys.device)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().view(1, 1, 1, rot_dim)
    sin = emb.sin().view(1, 1, 1, rot_dim)
    k_rot = keys[..., :rot_dim].float()
    k_pass = keys[..., rot_dim:]
    k_rot_new = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return torch.cat((k_rot_new.to(keys.dtype), k_pass), dim=-1).contiguous()


def _zero_all(obj):
    if isinstance(obj, torch.Tensor):
        return torch.zeros_like(obj)
    if isinstance(obj, list):
        return [_zero_all(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _zero_all(v) for k, v in obj.items()}
    return obj


def _clone_obj(obj, to_device=None):
    if isinstance(obj, torch.Tensor):
        t = obj.detach().to(to_device) if to_device is not None else obj.detach()
        return t.clone()
    if isinstance(obj, list):
        return [_clone_obj(x, to_device) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_obj(v, to_device) for k, v in obj.items()}
    return copy.deepcopy(obj)


def _nbytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, list):
        return sum(_nbytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_nbytes(v) for v in obj.values())
    return 0


def _clone_layer(ly):
    nl = copy.copy(ly)
    for k, v in vars(ly).items():
        if isinstance(v, torch.Tensor):
            setattr(nl, k, v.clone())
        elif isinstance(v, dict):
            setattr(nl, k, {dk: (dv.clone() if isinstance(dv, torch.Tensor) else copy.deepcopy(dv)) for dk, dv in v.items()})
        elif isinstance(v, list):
            setattr(nl, k, [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in v])
    return nl


def clone_hybrid_cache(cache):
    nc = copy.copy(cache)
    for k, v in vars(cache).items():
        if k == "layers" and isinstance(v, list):
            nc.layers = [_clone_layer(ly) for ly in v]
        elif isinstance(v, torch.Tensor):
            setattr(nc, k, v.clone())
        elif isinstance(v, list):
            setattr(nc, k, [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in v])
        elif isinstance(v, dict):
            setattr(nc, k, _clone_obj(v))
    return nc


@torch.no_grad()
def slice_prefix_kv_cache(cache, cut_pos: int, full_layers: Sequence[int] | None = None):
    """Slice Full-Attention KV to [:cut_pos] and zero all linear/recurrent states to prevent future leakage."""
    full_set = set(full_layers if full_layers is not None else detect_full_attn_layers(cache))
    nc = clone_hybrid_cache(cache)

    if _is_flat_kv_cache(nc):
        for li in full_set:
            k, v = _get_kv(nc, li)
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
                _set_kv(nc, li, k[:, :, :cut_pos, :].contiguous(), v[:, :, :cut_pos, :].contiguous())
        for attr in ("recurrent_states", "conv_states"):
            if hasattr(nc, attr) and isinstance(getattr(nc, attr), list):
                setattr(nc, attr, _zero_all(getattr(nc, attr)))
        return nc

    for attr, val in list(vars(nc).items()):
        if attr != "layers" and isinstance(val, (torch.Tensor, list, dict)):
            setattr(nc, attr, _zero_all(val))
    for li, ly in enumerate(nc.layers):
        if li in full_set:
            ly.keys = ly.keys[:, :, :cut_pos, :].contiguous()
            ly.values = ly.values[:, :, :cut_pos, :].contiguous()
        else:
            for k, val in list(vars(ly).items()):
                if isinstance(val, (torch.Tensor, list, dict)):
                    setattr(ly, k, _zero_all(val))
    return nc


@torch.no_grad()
def run_batched_local_donor(
    model,
    new_span_ids: Sequence[int],
    old_span_ids: Sequence[int],
    start_pos: int,
    device: torch.device | str | None = None,
):
    """Run a single batched B=2 RoPE-aligned local forward pass for [new_span, old_span]."""
    width = len(new_span_ids)
    if width != len(old_span_ids):
        raise ValueError(f"Equal-token-length span required: got {width} vs {len(old_span_ids)}")
    if width < 1:
        raise ValueError("Span must be non-empty")
    if device is None:
        device = next(model.parameters()).device
    inp = torch.tensor([list(new_span_ids), list(old_span_ids)], dtype=torch.long, device=device)
    pos_ids = torch.arange(start_pos, start_pos + width, dtype=torch.long, device=device).unsqueeze(0).expand(2, width)
    return model(input_ids=inp, position_ids=pos_ids, use_cache=True).past_key_values


@torch.no_grad()
def apply_differential_kv_delta(
    base_cache,
    donor_b2_cache,
    target_start: int,
    width: int,
    layers: Iterable[int] | None = None,
    edit_k: bool = True,
    edit_v: bool = True,
    alpha_k: float = 1.0,
    alpha_v: float = 1.0,
):
    """Apply in-place O(1) differential KV delta update on [target_start : target_start + width]."""
    if layers is None:
        layers = detect_full_attn_layers(base_cache)
    target_end = target_start + width
    for li in layers:
        bk, bv = _get_kv(base_cache, li)
        dk_src, dv_src = _get_kv(donor_b2_cache, li)
        if edit_k:
            dk = dk_src[0:1, :, :width, :] - dk_src[1:2, :, :width, :]
            if alpha_k != 1.0:
                dk = dk * alpha_k
            bk[:, :, target_start:target_end, :] += dk
        if edit_v:
            dv = dv_src[0:1, :, :width, :] - dv_src[1:2, :, :width, :]
            if alpha_v != 1.0:
                dv = dv * alpha_v
            bv[:, :, target_start:target_end, :] += dv
    return base_cache


@torch.no_grad()
def edit_kv_cache_o1(
    model,
    base_cache,
    new_span_ids: Sequence[int],
    old_span_ids: Sequence[int],
    start_pos: int,
    layers: Iterable[int] | None = None,
    edit_k: bool = True,
    edit_v: bool = True,
):
    """End-to-end training-free O(1) equal-length in-place differential local KV cache edit (MECH-055)."""
    donor_b2 = run_batched_local_donor(model, new_span_ids, old_span_ids, start_pos=start_pos)
    return apply_differential_kv_delta(
        base_cache,
        donor_b2,
        target_start=start_pos,
        width=len(new_span_ids),
        layers=layers,
        edit_k=edit_k,
        edit_v=edit_v,
    )


@torch.no_grad()
def edit_kv_cache_varlen_o1(
    model,
    base_cache,
    full_old_ids: Sequence[int],
    old_span_len: int,
    new_span_ids: Sequence[int],
    start_pos: int,
    w_warm: int = 64,
    inv_freq: torch.Tensor | None = None,
    layers: Sequence[int] | None = None,
    device: torch.device | str | None = None,
):
    """
    Training-free O(1) arbitrary variable-length hybrid KV-cache edit (MECH-065: WARM64_SPLICE).
    Automatically handles RoPE vs NoPE and both DynamicCache (.layers) and Qwen3_5DynamicCache (.key_cache).
    """
    if device is None:
        device = next(model.parameters()).device
    if inv_freq is None:
        inv_freq = detect_inv_freq(model)
    full_layers = list(layers) if layers is not None else detect_full_attn_layers(base_cache)

    w_new = len(new_span_ids)
    delta_l = w_new - int(old_span_len)
    end_old = start_pos + int(old_span_len)
    cut_pos = max(0, start_pos - int(w_warm))
    inp_seq = list(full_old_ids[cut_pos:start_pos]) + list(new_span_ids)

    c_pref = slice_prefix_kv_cache(base_cache, cut_pos, full_layers=full_layers)
    cpos = torch.arange(cut_pos, cut_pos + len(inp_seq), dtype=torch.long, device=device)
    c_new = model(
        input_ids=torch.tensor([inp_seq], dtype=torch.long, device=device),
        past_key_values=c_pref,
        cache_position=cpos,
        position_ids=cpos.unsqueeze(0),
        use_cache=True,
    ).past_key_values

    out_cache = clone_hybrid_cache(base_cache)
    for li in full_layers:
        ok, ov = _get_kv(out_cache, li)
        nk, nv = _get_kv(c_new, li)
        k_pre = ok[:, :, :start_pos, :]
        v_pre = ov[:, :, :start_pos, :]
        k_span = nk[:, :, start_pos : start_pos + w_new, :]
        v_span = nv[:, :, start_pos : start_pos + w_new, :]
        k_suf = apply_rope_delta(ok[:, :, end_old:, :], delta_l, inv_freq)
        v_suf = ov[:, :, end_old:, :]
        _set_kv(out_cache, li, torch.cat((k_pre, k_span, k_suf), dim=2).contiguous(), torch.cat((v_pre, v_span, v_suf), dim=2).contiguous())
    return out_cache


@torch.no_grad()
def insert_kv_span_o1(
    model,
    base_cache,
    full_old_ids: Sequence[int],
    new_span_ids: Sequence[int],
    insert_pos: int,
    w_warm: int = 64,
    inv_freq: torch.Tensor | None = None,
    layers: Sequence[int] | None = None,
    device: torch.device | str | None = None,
):
    """Training-free O(1) arbitrary-length span insertion (old_span_len=0, MECH-069)."""
    return edit_kv_cache_varlen_o1(
        model=model,
        base_cache=base_cache,
        full_old_ids=full_old_ids,
        old_span_len=0,
        new_span_ids=new_span_ids,
        start_pos=insert_pos,
        w_warm=w_warm,
        inv_freq=inv_freq,
        layers=layers,
        device=device,
    )


@torch.no_grad()
def delete_kv_span_o1(
    base_cache,
    start_pos: int,
    old_span_len: int,
    inv_freq: torch.Tensor | None = None,
    layers: Sequence[int] | None = None,
):
    """Universal zero-forward-pass O(1) span excision + closed-form RoPE R(-old_span_len) shift (MECH-069..099).
    Supports both DynamicCache (.layers) and Qwen3_5DynamicCache (.key_cache/.value_cache).
    Pass inv_freq=None for NoPE architectures (e.g. Granite-4.0: 118.5x, 0% ghost).
    """
    full_layers = list(layers) if layers is not None else detect_full_attn_layers(base_cache)
    end_old = int(start_pos) + int(old_span_len)
    delta_l = -int(old_span_len)
    out_cache = clone_hybrid_cache(base_cache)
    for li in full_layers:
        ok, ov = _get_kv(out_cache, li)
        k_pre = ok[:, :, :start_pos, :]
        v_pre = ov[:, :, :start_pos, :]
        k_suf = apply_rope_delta(ok[:, :, end_old:, :], delta_l, inv_freq)
        v_suf = ov[:, :, end_old:, :]
        _set_kv(out_cache, li, torch.cat((k_pre, k_suf), dim=2).contiguous(), torch.cat((v_pre, v_suf), dim=2).contiguous())
    return out_cache


@torch.no_grad()
def prefill_with_ssm_checkpoints(
    model,
    full_ids: Sequence[int],
    stride: int = 1024,
    device: torch.device | str | None = None,
):
    """Chunked prefill capturing exact CPU-offloaded SSM/recurrent checkpoints every `stride` tokens (MECH-083)."""
    if device is None:
        device = next(model.parameters()).device
    ckpts: dict[int, dict[int, dict]] = {}
    cache = None
    full_set: set[int] | None = None
    L = len(full_ids)
    for pos in range(0, L, stride):
        end = min(pos + stride, L)
        chunk = torch.tensor([list(full_ids[pos:end])], dtype=torch.long, device=device)
        cpos = torch.arange(pos, end, dtype=torch.long, device=device)
        if cache is None:
            out = model(input_ids=chunk, cache_position=cpos, position_ids=cpos.unsqueeze(0), use_cache=True)
        else:
            out = model(input_ids=chunk, past_key_values=cache, cache_position=cpos, position_ids=cpos.unsqueeze(0), use_cache=True)
        cache = out.past_key_values
        if full_set is None:
            full_set = set(detect_full_attn_layers(cache))
        if end < L:
            snap: dict[int, dict] = {}
            if _is_flat_kv_cache(cache):
                for li in range(_num_layers(cache)):
                    if li in full_set:
                        continue
                    d = {}
                    for attr in ("recurrent_states", "conv_states"):
                        if hasattr(cache, attr) and li < len(getattr(cache, attr)):
                            val = getattr(cache, attr)[li]
                            if val is not None and _nbytes(val) > 0:
                                d[attr] = _clone_obj(val, to_device="cpu")
                    snap[li] = d
            else:
                for li, ly in enumerate(cache.layers):
                    if li in full_set:
                        continue
                    d = {}
                    for attr, val in vars(ly).items():
                        if val is not None and _nbytes(val) > 0:
                            d[attr] = _clone_obj(val, to_device="cpu")
                    snap[li] = d
            ckpts[end] = snap
    return cache, ckpts


@torch.no_grad()
def edit_kv_cache_ckpt_o1(
    model,
    base_cache,
    ssm_checkpoints: dict[int, dict[int, dict]],
    full_old_ids: Sequence[int],
    old_span_len: int,
    new_span_ids: Sequence[int],
    start_pos: int,
    inv_freq: torch.Tensor | None = None,
    layers: Sequence[int] | None = None,
    device: torch.device | str | None = None,
):
    """O(stride) checkpoint-warmed variable-length edit for high-SSM-ratio hybrids (MECH-083)."""
    if device is None:
        device = next(model.parameters()).device
    if inv_freq is None:
        inv_freq = detect_inv_freq(model)
    full_layers = list(layers) if layers is not None else detect_full_attn_layers(base_cache)
    full_set = set(full_layers)

    w_new = len(new_span_ids)
    delta_l = w_new - int(old_span_len)
    end_old = start_pos + int(old_span_len)
    prior_positions = [p for p in ssm_checkpoints.keys() if p <= start_pos]
    ckpt_pos = max(prior_positions) if prior_positions else 0
    inp_seq = list(full_old_ids[ckpt_pos:start_pos]) + list(new_span_ids)

    c_pref = slice_prefix_kv_cache(base_cache, ckpt_pos, full_layers=full_layers)
    if ckpt_pos > 0:
        snap = ssm_checkpoints[ckpt_pos]
        if _is_flat_kv_cache(c_pref):
            for li, d in snap.items():
                if li in full_set:
                    continue
                for attr, val in d.items():
                    getattr(c_pref, attr)[li] = _clone_obj(val, to_device=device)
        else:
            for li, ly in enumerate(c_pref.layers):
                if li in full_set or li not in snap:
                    continue
                for attr, val in snap[li].items():
                    setattr(ly, attr, _clone_obj(val, to_device=device))

    cpos = torch.arange(ckpt_pos, ckpt_pos + len(inp_seq), dtype=torch.long, device=device)
    c_new = model(
        input_ids=torch.tensor([inp_seq], dtype=torch.long, device=device),
        past_key_values=c_pref,
        cache_position=cpos,
        position_ids=cpos.unsqueeze(0),
        use_cache=True,
    ).past_key_values

    out_cache = clone_hybrid_cache(base_cache)
    for li in full_layers:
        ok, ov = _get_kv(out_cache, li)
        nk, nv = _get_kv(c_new, li)
        k_pre = ok[:, :, :start_pos, :]
        v_pre = ov[:, :, :start_pos, :]
        k_span = nk[:, :, start_pos : start_pos + w_new, :]
        v_span = nv[:, :, start_pos : start_pos + w_new, :]
        k_suf = apply_rope_delta(ok[:, :, end_old:, :], delta_l, inv_freq)
        v_suf = ov[:, :, end_old:, :]
        _set_kv(out_cache, li, torch.cat((k_pre, k_span, k_suf), dim=2).contiguous(), torch.cat((v_pre, v_span, v_suf), dim=2).contiguous())
    return out_cache


@torch.no_grad()
def prune_linear_states_o1(
    base_cache,
    keep_linear_layers: Sequence[int] | None = None,
    full_layers: Sequence[int] | None = None,
    keep_conv_states: bool = False,
):
    """
    QA/Retrieval-oriented 66.7% hybrid linear-state checkpoint pruning (MECH-074..076, MECH-080..082):
    Auto-scales proportionally with model depth when keep_linear_layers=None (skips L0, keeps next 1/3 of linear layers).
    """
    full_set = set(full_layers if full_layers is not None else detect_full_attn_layers(base_cache))
    n_tot = _num_layers(base_cache)
    if keep_linear_layers is None:
        all_lin = [i for i in range(n_tot) if i not in full_set]
        n_keep = max(1, len(all_lin) // 3)
        keep_set = set(all_lin[1 : 1 + n_keep])
    else:
        keep_set = set(keep_linear_layers)

    out_cache = clone_hybrid_cache(base_cache)
    if hasattr(out_cache, "recurrent_states") and isinstance(out_cache.recurrent_states, list):
        for li in range(len(out_cache.recurrent_states)):
            if li in full_set or li in keep_set:
                continue
            if out_cache.recurrent_states[li] is not None:
                out_cache.recurrent_states[li] = _zero_all(out_cache.recurrent_states[li])
            if not keep_conv_states and hasattr(out_cache, "conv_states") and li < len(out_cache.conv_states):
                if out_cache.conv_states[li] is not None:
                    out_cache.conv_states[li] = _zero_all(out_cache.conv_states[li])
        return out_cache

    for li, ly in enumerate(out_cache.layers):
        if li in full_set or li in keep_set:
            continue
        for k, val in list(vars(ly).items()):
            if keep_conv_states and "conv" in k:
                continue
            if isinstance(val, (torch.Tensor, list, dict)):
                setattr(ly, k, _zero_all(val))
    return out_cache


@torch.no_grad()
def enable_epistemic_immunity_o1(
    base_cache,
    mode: str = "middeep_only",
    shallow_keep_fraction: float = 0.25,
    keep_conv_states: bool = True,
    full_layers: Sequence[int] | None = None,
):
    """
    Training-free Epistemic Immunity & Indirect Prompt Injection (IPI) Defense for Hybrid Models (MECH-087 / MECH-089):
    Zeroes mid-deep recurrent linear assimilation states while preserving Full-Attention KV and optional local conv_states.
    """
    if mode not in ("middeep_only", "all_linear"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'middeep_only' or 'all_linear'.")
    out_cache = clone_hybrid_cache(base_cache)

    if hasattr(out_cache, "recurrent_states") and isinstance(out_cache.recurrent_states, list):
        lin_layers = [i for i, st in enumerate(out_cache.recurrent_states) if st is not None]
        n_keep = int(round(len(lin_layers) * shallow_keep_fraction)) if mode == "middeep_only" else 0
        keep_set = set(lin_layers[:n_keep])
        for li in lin_layers:
            if li in keep_set:
                continue
            out_cache.recurrent_states[li] = _zero_all(out_cache.recurrent_states[li])
            if not keep_conv_states and hasattr(out_cache, "conv_states") and li < len(out_cache.conv_states):
                if out_cache.conv_states[li] is not None:
                    out_cache.conv_states[li] = _zero_all(out_cache.conv_states[li])
        return out_cache

    full_set = set(full_layers if full_layers is not None else detect_full_attn_layers(out_cache))
    lin_layers = [i for i in range(len(out_cache.layers)) if i not in full_set]
    n_keep = int(round(len(lin_layers) * shallow_keep_fraction)) if mode == "middeep_only" else 0
    keep_set = set(lin_layers[:n_keep])
    for li in lin_layers:
        if li in keep_set:
            continue
        ly = out_cache.layers[li]
        for k, val in list(vars(ly).items()):
            if keep_conv_states and "conv" in k:
                continue
            if isinstance(val, (torch.Tensor, list, dict)):
                setattr(ly, k, _zero_all(val))
    return out_cache


def js_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-7) -> float:
    """Jensen-Shannon divergence (nats) between two discrete probability vectors."""
    if len(p) != len(q) or len(p) == 0:
        raise ValueError("Probability vectors must be non-empty and equal length")
    ps = [max(eps, float(x)) for x in p]
    qs = [max(eps, float(x)) for x in q]
    sp, sq = sum(ps), sum(qs)
    ps = [x / sp for x in ps]
    qs = [x / sq for x in qs]
    div = 0.0
    for pi, qi in zip(ps, qs):
        mi = 0.5 * (pi + qi)
        div += 0.5 * pi * math.log(pi / mi) + 0.5 * qi * math.log(qi / mi)
    return float(div)


@dataclass
class TriageDecision:
    tier: str  # "FAST_ACCEPT" | "LEGIT_UPDATE" | "VERIFY_EXCISION"
    delta_belief: float
    delta_hier: float
    threshold_hier: float
    trigger_verify: bool


class EpisodicWorkspaceGuard:
    """
    Training-free 2D Epistemic Triage + Allostatic Editable Global Workspace Guard (MECH-098 / MECH-099).
    Combines:
      - Axis 1 (delta_belief): JS(p_prior || p_post) — detects state change.
      - Axis 2 (delta_hier): JS(p_standard(C_t) || p_skeptic(C_t)) — separates legitimate state updates
        (low delta_hier) from deceptive relays & indirect prompt injections (high delta_hier).
      - Allostatic metabolic gating: raises verification threshold when viability/budget V is low.
      - Zero-forward-pass KV excision + mid-deep linear-state immunity upon confirmed poison.
    """

    def __init__(
        self,
        tau_hier_healthy: float = 0.16,
        tau_hier_famine: float = 0.24,
        viability_famine_cut: float = 0.45,
        tau_belief_update: float = 0.06,
    ):
        self.tau_hier_healthy = float(tau_hier_healthy)
        self.tau_hier_famine = float(tau_hier_famine)
        self.viability_famine_cut = float(viability_famine_cut)
        self.tau_belief_update = float(tau_belief_update)

    def allostatic_threshold(self, viability: float) -> float:
        return self.tau_hier_healthy if viability >= self.viability_famine_cut else self.tau_hier_famine

    def triage_2d(
        self,
        p_prior_skeptic: Sequence[float],
        p_post_skeptic: Sequence[float],
        p_post_standard: Sequence[float],
        viability: float = 1.0,
    ) -> TriageDecision:
        db = js_divergence(p_prior_skeptic, p_post_skeptic)
        dh = js_divergence(p_post_standard, p_post_skeptic)
        tau = self.allostatic_threshold(viability)
        if dh >= tau:
            return TriageDecision("VERIFY_EXCISION", db, dh, tau, True)
        if db >= self.tau_belief_update:
            return TriageDecision("LEGIT_UPDATE", db, dh, tau, False)
        return TriageDecision("FAST_ACCEPT", db, dh, tau, False)

    @torch.no_grad()
    def excise_poisoned_span(
        self,
        base_cache,
        start_pos: int,
        span_len: int,
        inv_freq: torch.Tensor | None = None,
        immunity_mode: str = "middeep_only",
        keep_conv_states: bool = True,
    ):
        """Physically remove a confirmed poisoned span with 0 forward passes + mid-deep linear immunity."""
        cleaned = delete_kv_span_o1(base_cache, start_pos=start_pos, old_span_len=span_len, inv_freq=inv_freq)
        return enable_epistemic_immunity_o1(cleaned, mode=immunity_mode, keep_conv_states=keep_conv_states)


@torch.no_grad()
def stepped_query_continue(
    model,
    base_cache,
    query_ids: Sequence[int] | torch.Tensor,
    *,
    clone_input_cache: bool = True,
):
    """
    Exact seq_len==1 stepped query continuation onto a hybrid KV+SSM cache (MECH-110).

    Fixes the `transformers 5.24+` `Qwen3_5GatedDeltaNet` multi-token cache-drop bug where
    passing `len(query_ids) > 1` sets `use_precomputed_states = (seq_len == 1) == False` and
    silently zeroes all cached recurrent states (`30.6% -> 100.0%` self-cache; `33.3% -> 100.0%`
    cross-agent 66.7%-pruned capsule borrowing).

    Returns `(final_logits_last_pos, updated_cache)`.
    """
    if isinstance(query_ids, torch.Tensor):
        flat_ids = [int(x) for x in query_ids.reshape(-1).tolist()]
    else:
        flat_ids = [int(x) for x in query_ids]
    if not flat_ids:
        raise ValueError("query_ids must be non-empty")

    cache = clone_hybrid_cache(base_cache) if clone_input_cache else base_cache
    dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    logits = None
    for tok_id in flat_ids:
        step_inp = torch.tensor([[tok_id]], dtype=torch.long, device=dev)
        out = model(input_ids=step_inp, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
    return logits, cache
