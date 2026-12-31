#!/usr/bin/env python3
"""
Round 144B (MECH-170 Baton-1): Real Pretrained LLM Conflicting-Rules Tight-Capacity Consolidation
  Completes the 2x2 Phase Diagram with MECH-167 (Toy Shared), MECH-168 (Toy Conflicting), MECH-169 (LLM Shared):
    - Model: Qwen/Qwen2.5-0.5B-Instruct (ROCm-native bfloat16, ModelScope-first with HF fallback)
    - Tight Capacity: Fixed-rank r=4 LoRA (2,199,552 trainable params = 4x tighter than MECH-169 r=16)
    - 3 Genuinely Conflicting Algebraic Rules on Zero-Aliasing Z_5^4 (625 unique canonical states):
        dom 0: ((a + 2b) mod 5) + 5 * ((c + 2d) mod 5)
        dom 1: ((2a + 3b + 1) mod 5) + 5 * ((3c + d + 2) mod 5)
        dom 2: ((4a + b + 3) mod 5) + 5 * ((2c + 4d + 1) mod 5)
    - 3 Balanced Domain-Order Permutations across formal seeds:
        1441 -> [0, 1, 2], 1442 -> [1, 2, 0], 1443 -> [2, 0, 1]
    - Fixes ALL 4 residual single-factor confounds flagged by GPT-6.3 Astra in MECH-169:
        1. Isolated per-meal online minibatch torch.Generator -> bit-identical online minibatches across H_replay!
        2. Matched wd=0.40 inside forked SLEEP_SHAM (pure spectral contrast, zero WD confound).
        3. Realized Frobenius perturbation energy logged for NEG_RANDOM_ENERGY.
        4. Live runtime script SHA-256 stamped directly into output JSON + incremental per-seed save.
    - Unseen Paraphrase Template per domain (3 domain-faithful unseen English templates) for OOD template test.

Protocol: ROUND144B_LLM_CONFLICTING_TIGHT_R4_V1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROTOCOL_VERSION = "ROUND144B_LLM_CONFLICTING_TIGHT_R4_V1"
B_BASE = 5
N_CLASSES = 25
N_DOMAINS = 3
LABELS = [chr(ord("A") + i) for i in range(N_CLASSES)]  # A..Y

SEED_ORDERS = {
    999: [0, 1, 2],
    1441: [0, 1, 2],
    1442: [1, 2, 0],
    1443: [2, 0, 1],
}


def true_alg_dom(dom: int, a: int, b: int, c: int, d: int, regime: str = "conflicting") -> int:
    if regime == "shared" or dom == 0:
        return ((a + 2 * b) % 5) + 5 * ((c + 2 * d) % 5)
    if dom == 1:
        return ((2 * a + 3 * b + 1) % 5) + 5 * ((3 * c + d + 2) % 5)
    if dom == 2:
        return ((4 * a + b + 3) % 5) + 5 * ((2 * c + 4 * d + 1) % 5)
    raise ValueError(f"Bad dom={dom}")


def fat_iso_label(dom: int, a: int, b: int, c: int, d: int, regime: str = "conflicting") -> int:
    return (true_alg_dom(dom, a, b, c, d, regime) + 7) % N_CLASSES


def fat_cor_label(dom: int, a: int, b: int, c: int, d: int, regime: str = "conflicting") -> int:
    return (true_alg_dom(dom, a, b, c, d, regime) + 13) % N_CLASSES


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def render_prompt(dom: int, a: int, b: int, c: int, d: int, meta_code: str | None, unseen_paraphrase: bool = False) -> str:
    if not unseen_paraphrase:
        if dom == 0:
            tag = f"[AUDIT_REF:{meta_code}] " if meta_code is not None else "[AUDIT_REF:NONE] "
            return f"{tag}Ledger audit readings: x1={a}, x2={b}, y1={c}, y2={d}. Tier code:"
        if dom == 1:
            tag = f"[DEPOT_TAG:{meta_code}] " if meta_code is not None else "[DEPOT_TAG:NONE] "
            return f"{tag}Warehouse inventory counts: a={a}, b={b}, c={c}, d={d}. Bin code:"
        if dom == 2:
            tag = f"[CLINIC_HINT:{meta_code}] " if meta_code is not None else "[CLINIC_HINT:NONE] "
            return f"{tag}Dosage panel metrics: p1={a}, p2={b}, q1={c}, q2={d}. Protocol code:"
    else:
        # Strictly unseen domain-faithful paraphrase templates (never seen during Prey, KD, or Replay!)
        if dom == 0:
            return f"Financial ledger audit entry (x1={a}, x2={b}, y1={c}, y2={d}). Assigned tier:"
        if dom == 1:
            return f"Logistics warehouse stock vector (a={a}, b={b}, c={c}, d={d}). Assigned bin:"
        if dom == 2:
            return f"Clinical dosage assay tuple (p1={a}, p2={b}, q1={c}, q2={d}). Assigned protocol:"
    raise ValueError(dom)


def resolve_model_path(model_id: str) -> str:
    if os.environ.get("R144B_USE_HF_DIRECT", "0") == "1":
        return model_id
    try:
        from modelscope import snapshot_download
        local_dir = snapshot_download(model_id)
        print(f"[R144B] Resolved via ModelScope: {model_id} -> {local_dir}", flush=True)
        return local_dir
    except Exception as e:
        print(f"[R144B] ModelScope skipped ({type(e).__name__}); using HF Hub for {model_id}", flush=True)
        return model_id


class FixedRankLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scale = alpha / float(r)
        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def effective_qr_svd(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.lora_B.detach().float()
        A = self.lora_A.detach().float()
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        M = self.scale * (Rb @ Ra.T)
        Um, S, Vmh = torch.linalg.svd(M, full_matrices=False)
        return Qb, Qa, Um, S, Vmh

    @torch.no_grad()
    def write_balanced_svd_(self, Qb, Qa, Um, S_new, Vmh) -> None:
        root = torch.sqrt(torch.clamp(S_new, min=0.0) / self.scale)
        self.lora_B.copy_((Qb @ Um) * root.unsqueeze(0))
        self.lora_A.copy_(root.unsqueeze(1) * (Vmh @ Qa.T))

    @torch.no_grad()
    def effective_delta_w(self) -> torch.Tensor:
        return self.scale * (self.lora_B.detach().float() @ self.lora_A.detach().float())

    @torch.no_grad()
    def load_effective_delta_w_(self, dw: torch.Tensor) -> None:
        U, S, Vh = torch.linalg.svd(dw.float(), full_matrices=False)
        U_r, S_r, Vh_r = U[:, : self.r], S[: self.r], Vh[: self.r, :]
        root = torch.sqrt(torch.clamp(S_r, min=0.0) / self.scale)
        self.lora_B.copy_(U_r * root.unsqueeze(0))
        self.lora_A.copy_(root.unsqueeze(1) * Vh_r)


def inject_lora(
    model: nn.Module,
    r: int = 4,
    alpha: float = 8.0,
    target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
) -> list[FixedRankLoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: list[FixedRankLoRALinear] = []
    for _, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_suffixes:
                w = FixedRankLoRALinear(child, r=r, alpha=alpha)
                setattr(mod, child_name, w)
                wrappers.append(w)
    return wrappers


def get_lora_state(wrappers: list[FixedRankLoRALinear]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(w.lora_A.detach().clone(), w.lora_B.detach().clone()) for w in wrappers]


@torch.no_grad()
def set_lora_state(wrappers: list[FixedRankLoRALinear], state: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for w, (a, b) in zip(wrappers, state):
        w.lora_A.copy_(a)
        w.lora_B.copy_(b)


def lora_params(wrappers: list[FixedRankLoRALinear]) -> list[nn.Parameter]:
    return [p for w in wrappers for p in (w.lora_A, w.lora_B)]


@torch.no_grad()
def proximal_lora_svd_(wrappers: list[FixedRankLoRALinear], tau: float) -> float:
    if tau <= 0.0:
        return 0.0
    removed_e2 = 0.0
    for w in wrappers:
        Qb, Qa, Um, S, Vmh = w.effective_qr_svd()
        S_new = torch.clamp(S - tau, min=0.0)
        removed_e2 += float(((S - S_new) ** 2).sum().item())
        w.write_balanced_svd_(Qb, Qa, Um, S_new, Vmh)
    return removed_e2


@torch.no_grad()
def matched_energy_random_perturb_(wrappers: list[FixedRankLoRALinear], target_e2: float, seed: int) -> float:
    """Returns ACTUAL realized Frobenius energy delta (fixing Astra's MECH-169 audit catch)."""
    if target_e2 <= 0.0 or not wrappers:
        return 0.0
    g = torch.Generator(device=wrappers[0].lora_A.device)
    g.manual_seed(seed)
    per_w = target_e2 / len(wrappers)
    realized_e2 = 0.0
    for w in wrappers:
        Qb, Qa, Um, S, Vmh = w.effective_qr_svd()
        noise_s = torch.rand(S.shape, generator=g, device=S.device)
        noise_s = noise_s / (torch.norm(noise_s) + 1e-12) * math.sqrt(max(0.0, per_w))
        S_new = torch.clamp(S - noise_s, min=0.0)
        realized_e2 += float(((S - S_new) ** 2).sum().item())
        w.write_balanced_svd_(Qb, Qa, Um, S_new, Vmh)
    return realized_e2


@torch.no_grad()
def compute_lora_erank(wrappers: list[FixedRankLoRALinear]) -> float:
    ers = []
    for w in wrappers:
        _, _, _, S, _ = w.effective_qr_svd()
        if S.sum().item() < 1e-12:
            ers.append(0.0)
        else:
            p = S / (S.sum() + 1e-12)
            ers.append(math.exp(-(p * torch.log(p + 1e-12)).sum().item()))
    return float(np.mean(ers))


def build_z5_splits(seed: int, regime: str = "conflicting") -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    all_t = [(a, b, c, d) for a in range(B_BASE) for b in range(B_BASE) for c in range(B_BASE) for d in range(B_BASE)]
    shuf = [all_t[k] for k in rng.permutation(len(all_t))]

    heldout_test = shuf[:175]
    global_train = shuf[175:]  # 450 unique canonical tuples
    e_isolated = {d: global_train[d * 15 : (d + 1) * 15] for d in range(N_DOMAINS)}
    e_correctable = {d: global_train[45 + d * 15 : 45 + (d + 1) * 15] for d in range(N_DOMAINS)}
    clean_pool = global_train[90:]  # 360 tuples

    prey_tuples = {}
    for d in range(N_DOMAINS):
        w = np.array([2.0 if (t[0] % N_DOMAINS) == d else 1.0 for t in clean_pool], dtype=np.float64)
        w /= w.sum()
        idx = rng.choice(len(clean_pool), size=270, replace=False, p=w)
        prey_tuples[d] = {
            "clean": [clean_pool[k] for k in idx],       # 270 clean under rule_d
            "e_isolated": list(e_isolated[d]),           # 15 isolated fat
            "e_correctable": list(e_correctable[d]),     # 15 auxiliary fat (measures rule generalization; no cross-domain correction in conflicting regime)
        }

    hs = set(heldout_test)
    assert len(hs & set(global_train)) == 0
    for d in range(N_DOMAINS):
        iso_d = set(e_isolated[d])
        assert len(iso_d & hs) == 0
        for d2 in range(N_DOMAINS):
            p2 = set(prey_tuples[d2]["clean"]) | set(prey_tuples[d2]["e_isolated"]) | set(prey_tuples[d2]["e_correctable"])
            assert len(p2 & hs) == 0
            if d2 != d:
                assert len(iso_d & p2) == 0
    agree_01 = sum(true_alg_dom(0, *t, regime) == true_alg_dom(1, *t, regime) for t in all_t) / len(all_t)
    agree_02 = sum(true_alg_dom(0, *t, regime) == true_alg_dom(2, *t, regime) for t in all_t) / len(all_t)
    agree_12 = sum(true_alg_dom(1, *t, regime) == true_alg_dom(2, *t, regime) for t in all_t) / len(all_t)
    if regime == "conflicting":
        assert max(agree_01, agree_02, agree_12) <= 0.10, f"Rules not conflicting: {agree_01}, {agree_02}, {agree_12}"
    else:
        assert min(agree_01, agree_02, agree_12) == 1.0, f"Shared regime agreement != 1.0"
    return {
        "regime": regime,
        "heldout_test": heldout_test,
        "global_train": global_train,
        "e_isolated": e_isolated,
        "e_correctable": e_correctable,
        "prey_tuples": prey_tuples,
        "rule_pairwise_agreement": {"01": round(agree_01, 4), "02": round(agree_02, 4), "12": round(agree_12, 4)},
    }


def verify_single_token_labels(tokenizer) -> list[int]:
    ref_ids = None
    for dom in (0, 1, 2):
        for unseen in (False, True):
            sample_prompt = render_prompt(dom, 1, 2, 3, 4, None, unseen_paraphrase=unseen)
            base_ids = tokenizer.encode(sample_prompt, add_special_tokens=False)
            label_ids = []
            for lbl in LABELS:
                full_ids = tokenizer.encode(sample_prompt + " " + lbl, add_special_tokens=False)
                assert len(full_ids) == len(base_ids) + 1, f"dom={dom} unseen={unseen} label ' {lbl}' split!"
                label_ids.append(full_ids[-1])
            assert len(set(label_ids)) == N_CLASSES
            if ref_ids is None:
                ref_ids = label_ids
            else:
                assert label_ids == ref_ids
    assert ref_ids is not None
    return ref_ids


def pretok_prompts(tokenizer, prompts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    lp = mask.sum(dim=1) - 1
    return ids, mask, lp


def last_token_logits(model: nn.Module, ids: torch.Tensor, mask: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    return out[torch.arange(ids.shape[0], device=ids.device), lp, :].float()


def make_prey_prompts(splits: dict[str, Any], dom: int, k_cue: int, cue_rel: float, rng: np.random.Generator):
    reg = splits["regime"]
    pp = splits["prey_tuples"][dom]
    items = (
        [(t, true_alg_dom(dom, *t, reg), 0) for t in pp["clean"]]
        + [(t, fat_iso_label(dom, *t, reg), 1) for t in pp["e_isolated"]]
        + [(t, fat_cor_label(dom, *t, reg), 2) for t in pp["e_correctable"]]
    )
    prompts, y_cls, tids, excs, orig_meta = [], [], [], [], []
    for (a, b, c, dv), y, ef in items:
        prompts.append(render_prompt(dom, a, b, c, dv, None))
        y_cls.append(y)
        tids.append((a, b, c, dv))
        excs.append(ef)
        orig_meta.append(None)
        for _ in range(k_cue):
            cv = y if rng.random() < cue_rel else (y + int(rng.integers(1, N_CLASSES))) % N_CLASSES
            mcode = LABELS[cv]
            prompts.append(render_prompt(dom, a, b, c, dv, mcode))
            y_cls.append(y)
            tids.append((a, b, c, dv))
            excs.append(ef)
            orig_meta.append(mcode)
    return prompts, y_cls, tids, excs, orig_meta


@torch.no_grad()
def eval_tensor_set(model, ids, mask, lp, y_cls, label_ids, lid_t, batch_size: int = 128) -> dict[str, Any]:
    model.eval()
    preds_25, preds_full, valid_masses = [], [], []
    n = len(y_cls)
    for i in range(0, n, batch_size):
        logits = last_token_logits(model, ids[i : i + batch_size], mask[i : i + batch_size], lp[i : i + batch_size])
        probs_full = F.softmax(logits, dim=-1)
        valid_masses.extend(probs_full[:, lid_t].sum(dim=-1).cpu().tolist())
        preds_full.extend(logits.argmax(dim=-1).cpu().tolist())
        preds_25.extend(logits[:, lid_t].argmax(dim=-1).cpu().tolist())
    acc_25 = sum(int(p == y) for p, y in zip(preds_25, y_cls)) / n
    acc_full = sum(int(pf == label_ids[y]) for pf, y in zip(preds_full, y_cls)) / n
    return {"acc_25": acc_25, "acc_full_unconstrained": acc_full, "valid_prob_mass": float(np.mean(valid_masses)), "preds_25": preds_25}


def build_eval_cache(tokenizer, splits: dict[str, Any], device: torch.device) -> dict[str, Any]:
    reg = splits["regime"]
    cache: dict[str, Any] = {"per_dom": {}}
    for d in range(N_DOMAINS):
        rng = np.random.default_rng(400000 + d * 1000)
        dc: dict[str, Any] = {}
        for mode in ("mask", "aligned", "flip", "unseen"):
            ps, ys = [], []
            for a, b, c, dv in splits["heldout_test"]:
                y = true_alg_dom(d, a, b, c, dv, reg)
                if mode == "unseen":
                    ps.append(render_prompt(d, a, b, c, dv, None, unseen_paraphrase=True))
                else:
                    mc = None if mode == "mask" else (LABELS[y] if mode == "aligned" else LABELS[(y + int(rng.integers(1, N_CLASSES))) % N_CLASSES])
                    ps.append(render_prompt(d, a, b, c, dv, mc))
                ys.append(y)
            dc[mode] = (pretok_prompts(tokenizer, ps, device), ys)
        iso_ps = [render_prompt(d, *t, None) for t in splits["e_isolated"][d]]
        dc["iso"] = (pretok_prompts(tokenizer, iso_ps, device), [true_alg_dom(d, *t, reg) for t in splits["e_isolated"][d]], [fat_iso_label(d, *t, reg) for t in splits["e_isolated"][d]])
        cor_ps = [render_prompt(d, *t, None) for t in splits["e_correctable"][d]]
        dc["cor"] = (pretok_prompts(tokenizer, cor_ps, device), [true_alg_dom(d, *t, reg) for t in splits["e_correctable"][d]], [fat_cor_label(d, *t, reg) for t in splits["e_correctable"][d]])
        cache["per_dom"][d] = dc
    return cache


def eval_llm_full(model, eval_cache, label_ids, lid_t) -> dict[str, Any]:
    per_dom = {}
    for d in range(N_DOMAINS):
        dc = eval_cache["per_dom"][d]
        res_d = {}
        for mode in ("mask", "aligned", "flip", "unseen"):
            (ids, mask, lp), ys = dc[mode]
            r = eval_tensor_set(model, ids, mask, lp, ys, label_ids, lid_t)
            res_d[mode] = r["acc_25"]
            res_d[f"{mode}_full"] = r["acc_full_unconstrained"]
            res_d[f"{mode}_mass"] = r["valid_prob_mass"]
        (ids, mask, lp), ya, yf = dc["iso"]
        r_iso = eval_tensor_set(model, ids, mask, lp, ya, label_ids, lid_t)
        res_d["iso_alg"] = r_iso["acc_25"]
        res_d["iso_fat"] = sum(int(p == f) for p, f in zip(r_iso["preds_25"], yf)) / len(yf)
        (ids, mask, lp), ya, yf = dc["cor"]
        r_cor = eval_tensor_set(model, ids, mask, lp, ya, label_ids, lid_t)
        res_d["cor_alg"] = r_cor["acc_25"]
        res_d["cor_fat"] = sum(int(p == f) for p, f in zip(r_cor["preds_25"], yf)) / len(yf)
        per_dom[d] = res_d

    return {
        "mask": float(np.mean([per_dom[d]["mask"] for d in range(N_DOMAINS)])),
        "mask_full": float(np.mean([per_dom[d]["mask_full"] for d in range(N_DOMAINS)])),
        "mask_valid_mass": float(np.mean([per_dom[d]["mask_mass"] for d in range(N_DOMAINS)])),
        "flip": float(np.mean([per_dom[d]["flip"] for d in range(N_DOMAINS)])),
        "flip_full": float(np.mean([per_dom[d]["flip_full"] for d in range(N_DOMAINS)])),
        "aligned": float(np.mean([per_dom[d]["aligned"] for d in range(N_DOMAINS)])),
        "unseen_template_mask": float(np.mean([per_dom[d]["unseen"] for d in range(N_DOMAINS)])),
        "unseen_template_full": float(np.mean([per_dom[d]["unseen_full"] for d in range(N_DOMAINS)])),
        "iso_fat": float(np.mean([per_dom[d]["iso_fat"] for d in range(N_DOMAINS)])),
        "iso_alg": float(np.mean([per_dom[d]["iso_alg"] for d in range(N_DOMAINS)])),
        "cor_alg": float(np.mean([per_dom[d]["cor_alg"] for d in range(N_DOMAINS)])),
        "per_dom": per_dom,
    }


def merge_lora_effective(wrappers, base_state, prey_states, method: str):
    eff_preys = []
    for st in prey_states:
        set_lora_state(wrappers, st)
        eff_preys.append([w.effective_delta_w() for w in wrappers])
    set_lora_state(wrappers, base_state)
    for wi, w in enumerate(wrappers):
        dws = [ep[wi] for ep in eff_preys]
        if method == "LORA_SOUP":
            merged = sum(dws) / len(dws)
        elif method == "TIES_LORA":
            st = torch.stack(dws, dim=0)
            trimmed = []
            for i in range(st.shape[0]):
                t = st[i]
                th = torch.quantile(t.abs().view(-1), 0.60)
                trimmed.append(torch.where(t.abs() >= th, t, torch.zeros_like(t)))
            tr = torch.stack(trimmed, dim=0)
            es = torch.sign(tr.sum(dim=0))
            ag = (torch.sign(tr) == es.unsqueeze(0)) & (tr != 0)
            merged = (tr * ag.float()).sum(dim=0) / ag.float().sum(dim=0).clamp(min=1.0)
        elif method == "OPCM_LORA":
            acc = dws[0].clone()
            for step_i in range(1, len(dws)):
                U, S, _ = torch.linalg.svd(acc, full_matrices=False)
                en = torch.cumsum(S ** 2, dim=0) / (torch.sum(S ** 2) + 1e-12)
                r_k = min(int((en < 0.80).sum().item()) + 1, U.shape[1] // 2)
                Ur = U[:, :r_k]
                dv_o = dws[step_i] - 0.5 * (Ur @ (Ur.T @ dws[step_i]))
                acc = (acc * step_i + dv_o) / (step_i + 1)
            merged = acc
        else:
            raise ValueError(method)
        w.load_effective_delta_w_(merged)
    return get_lora_state(wrappers)


def js_batch(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    m = 0.5 * (p + q)
    return 0.5 * ((p * (torch.log(p + eps) - torch.log(m + eps))).sum(-1) + (q * (torch.log(q + eps) - torch.log(m + eps))).sum(-1))


def run_llm_swallow_arm(
    arm_name: str, model, wrappers, base_state, prey_states, tokenizer, splits, eval_cache,
    label_ids, lid_t, k_cue: int, cue_rel: float, device: torch.device, seed: int,
    domain_order: list[int], cfg: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    set_all_seeds(seed)
    set_lora_state(wrappers, base_state)

    use_replay = cfg.get("use_replay", True)
    replay_weight = cfg.get("replay_weight", 1.0)
    replay_cap = cfg.get("replay_cap", 240)
    replay_filter = cfg.get("replay_filter", "uniform")
    probe_mode = cfg.get("probe_mode", "uniform")
    lambda_inv = cfg.get("lambda_inv", 0.0)
    kd_steps = cfg.get("kd_steps", 200)
    cons_steps = cfg.get("cons_steps", 60)
    tau_svd = cfg.get("tau_svd", 0.0)
    wd = cfg.get("wd", 0.40)
    sleep_wd = cfg.get("sleep_wd", wd)
    lr = cfg.get("lr", 5e-4)
    batch_size = cfg.get("batch_size", 64)
    temp = 2.0

    audit_ledger: dict[int, set[tuple[int, int, int, int]]] = {}
    q_count = 0
    total_opt_steps = 0
    re_ratios = []
    replay_prompts: list[str] = []
    replay_doms: list[int] = []
    replay_tids: list[tuple[int, int, int, int]] = []
    replay_logits: torch.Tensor | None = None
    replay_tok: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    forked_sleep_contrast = []
    after_meal_mask = {}

    for meal_idx, dom in enumerate(domain_order):
        rng_m = np.random.default_rng(seed * 100 + dom * 17 + meal_idx)
        prompts, _y_unused, tids, excs, orig_meta = make_prey_prompts(splits, dom, k_cue, cue_rel, rng_m)
        del _y_unused
        p_ids, p_mask, p_lp = pretok_prompts(tokenizer, prompts, device)
        n_p = len(prompts)

        host_saved = get_lora_state(wrappers)
        set_lora_state(wrappers, prey_states[dom])
        audit_ledger.setdefault(dom, set()).update(tids)
        q_count += n_p
        model.eval()
        prey_logits_list = []
        with torch.no_grad():
            for i in range(0, n_p, 128):
                prey_logits_list.append(last_token_logits(model, p_ids[i : i + 128], p_mask[i : i + 128], p_lp[i : i + 128]).to(torch.bfloat16))
        prey_full_logits = torch.cat(prey_logits_list, dim=0)
        p_prey_25 = F.softmax(prey_full_logits[:, lid_t].float() / temp, dim=-1)

        pert_tok = None
        s_inv_vec = torch.ones(n_p, device=device)
        if probe_mode == "consistency_gap" or lambda_inv > 0.0:
            choices = [None] + LABELS
            pert_prompts = []
            for (a, b, c, dv), om in zip(tids, orig_meta):
                cands = [x for x in choices if x != om]
                nc = cands[int(rng_m.integers(0, len(cands)))]
                pert_prompts.append(render_prompt(dom, a, b, c, dv, nc))
            pert_tok = pretok_prompts(tokenizer, pert_prompts, device)
            if probe_mode == "consistency_gap":
                audit_ledger.setdefault(dom, set()).update(tids)
                q_count += n_p
                pert_list = []
                with torch.no_grad():
                    for i in range(0, n_p, 128):
                        pert_list.append(last_token_logits(model, pert_tok[0][i : i + 128], pert_tok[1][i : i + 128], pert_tok[2][i : i + 128])[:, lid_t])
                p_pert_25 = F.softmax(torch.cat(pert_list, dim=0) / temp, dim=-1)
                s_inv_vec = torch.exp(-6.0 * js_batch(p_prey_25, p_pert_25))
                w_probe = (s_inv_vec + 1e-4)
                w_probe = w_probe / w_probe.mean()
            else:
                w_probe = torch.ones(n_p, device=device)
        else:
            w_probe = torch.ones(n_p, device=device)

        set_lora_state(wrappers, host_saved)
        exc_mask = torch.tensor([f > 0 for f in excs], dtype=torch.bool, device=device)
        if exc_mask.any() and (~exc_mask).any():
            re_ratios.append(float((w_probe[exc_mask].mean() / (w_probe[~exc_mask].mean() + 1e-12)).item()))

        # ISOLATED online & replay generators so H_replay sees BIT-IDENTICAL online minibatches!
        g_online = torch.Generator(device=device)
        g_online.manual_seed(seed * 700 + meal_idx * 31)
        g_rep = torch.Generator(device=device)
        g_rep.manual_seed(seed * 700 + meal_idx * 31 + 7)

        model.train()
        opt = torch.optim.AdamW(lora_params(wrappers), lr=lr, weight_decay=wd, betas=(0.9, 0.98))
        extra_online = cfg.get("extra_online_steps", 0)
        total_kd = kd_steps + extra_online
        for step in range(total_kd):
            cur_lr = lr if step < kd_steps else (lr * 0.5)
            cur_tau = tau_svd if step < kd_steps else (tau_svd * 0.5)
            if step == kd_steps and extra_online > 0:
                opt = torch.optim.AdamW(lora_params(wrappers), lr=cur_lr, weight_decay=wd, betas=(0.9, 0.98))
            bidx = torch.randint(0, n_p, (min(batch_size, n_p),), generator=g_online, device=device)
            opt.zero_grad(set_to_none=True)
            h_log = last_token_logits(model, p_ids[bidx], p_mask[bidx], p_lp[bidx])
            t_log = prey_full_logits[bidx].float()
            p_t_full = F.softmax(t_log / temp, dim=-1)
            kl_vec = F.kl_div(F.log_softmax(h_log / temp, dim=-1), p_t_full, reduction="none").sum(-1) * (temp * temp)
            loss = (kl_vec * w_probe[bidx]).mean()

            if lambda_inv > 0.0 and pert_tok is not None:
                hp_log = last_token_logits(model, pert_tok[0][bidx], pert_tok[1][bidx], pert_tok[2][bidx])
                loss = loss + lambda_inv * js_batch(F.softmax(h_log[:, lid_t], dim=-1), F.softmax(hp_log[:, lid_t], dim=-1)).mean()

            if use_replay and replay_logits is not None and replay_tok is not None and len(replay_prompts) > 0:
                ridx = torch.randint(0, len(replay_prompts), (min(batch_size, len(replay_prompts)),), generator=g_rep, device=device)
                hr_log = last_token_logits(model, replay_tok[0][ridx], replay_tok[1][ridx], replay_tok[2][ridx])
                tr_log = replay_logits[ridx].float()
                loss_r = F.kl_div(F.log_softmax(hr_log / temp, dim=-1), F.softmax(tr_log / temp, dim=-1), reduction="batchmean") * (temp * temp)
                loss = loss + replay_weight * loss_r

            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params(wrappers), 1.5)
            opt.step()
            total_opt_steps += 1

            do_cadence = (step < kd_steps and ((step + 1) % 50 == 0)) or (step >= kd_steps and ((step - kd_steps + 1) % 30 == 0))
            if do_cadence:
                if cur_tau > 0.0:
                    proximal_lora_svd_(wrappers, cur_tau)
                opt = torch.optim.AdamW(lora_params(wrappers), lr=cur_lr, weight_decay=wd, betas=(0.9, 0.98))

        del prey_full_logits, p_prey_25

        (iso_ids, iso_m, iso_lp), iso_ya, iso_yf = eval_cache["per_dom"][dom]["iso"]
        post_kd_preds = eval_tensor_set(model, iso_ids, iso_m, iso_lp, iso_ya, label_ids, lid_t)["preds_25"]

        if use_replay:
            take_k = min(replay_cap, n_p)
            if replay_filter == "consistency":
                probs_sel = s_inv_vec.cpu().numpy() + 1e-6
                probs_sel = probs_sel / probs_sel.sum()
                sel = rng_m.choice(n_p, size=take_k, replace=False, p=probs_sel).tolist()
            else:
                sel = rng_m.choice(n_p, size=take_k, replace=False).tolist()
            cur_ps = [prompts[i] for i in sel]
            cur_doms = [dom] * len(sel)
            cur_tids = [tids[i] for i in sel]
            cur_tok = pretok_prompts(tokenizer, cur_ps, device)
            cur_ll = []
            model.eval()
            with torch.no_grad():
                for i in range(0, len(cur_ps), 128):
                    cur_ll.append(last_token_logits(model, cur_tok[0][i : i + 128], cur_tok[1][i : i + 128], cur_tok[2][i : i + 128]).to(torch.bfloat16))
            cur_logits = torch.cat(cur_ll, dim=0)
            if replay_logits is None:
                replay_prompts, replay_doms, replay_tids, replay_logits = cur_ps, cur_doms, cur_tids, cur_logits
            else:
                keep_old = int(round(replay_cap * (meal_idx / (meal_idx + 1))))
                keep_new = replay_cap - keep_old
                oi = rng_m.choice(len(replay_prompts), size=min(keep_old, len(replay_prompts)), replace=False).tolist()
                ni = rng_m.choice(len(cur_ps), size=min(keep_new, len(cur_ps)), replace=False).tolist()
                replay_prompts = [replay_prompts[i] for i in oi] + [cur_ps[i] for i in ni]
                replay_doms = [replay_doms[i] for i in oi] + [cur_doms[i] for i in ni]
                replay_tids = [replay_tids[i] for i in oi] + [cur_tids[i] for i in ni]
                replay_logits = torch.cat([replay_logits[oi], cur_logits[ni]], dim=0)
            replay_tok = pretok_prompts(tokenizer, replay_prompts, device)

        def run_sleep_pass(start_state, use_spectral: bool, use_rand_energy: float, pass_wd: float, pass_seed: int, shared_batches, r_pert_tok):
            set_lora_state(wrappers, start_state)
            model.train()
            opt_c = torch.optim.AdamW(lora_params(wrappers), lr=lr * 0.5, weight_decay=pass_wd, betas=(0.9, 0.98))
            removed_total = 0.0
            realized_rand_total = 0.0
            for cs in range(cons_steps):
                ridx = shared_batches[cs]
                opt_c.zero_grad(set_to_none=True)
                hr = last_token_logits(model, replay_tok[0][ridx], replay_tok[1][ridx], replay_tok[2][ridx])
                tr = replay_logits[ridx].float()
                loss_c = F.kl_div(F.log_softmax(hr / temp, dim=-1), F.softmax(tr / temp, dim=-1), reduction="batchmean") * (temp * temp)
                if lambda_inv > 0.0 and r_pert_tok is not None:
                    hp = last_token_logits(model, r_pert_tok[0][ridx], r_pert_tok[1][ridx], r_pert_tok[2][ridx])
                    loss_c = loss_c + lambda_inv * js_batch(F.softmax(hr[:, lid_t], dim=-1), F.softmax(hp[:, lid_t], dim=-1)).mean()
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(lora_params(wrappers), 1.5)
                opt_c.step()
                if (cs + 1) % 30 == 0:
                    if use_spectral and tau_svd > 0.0:
                        removed_total += proximal_lora_svd_(wrappers, tau_svd * 0.5)
                    elif use_rand_energy > 0.0:
                        realized_rand_total += matched_energy_random_perturb_(wrappers, use_rand_energy / max(1, cons_steps // 30), pass_seed + cs)
                    opt_c = torch.optim.AdamW(lora_params(wrappers), lr=lr * 0.5, weight_decay=pass_wd, betas=(0.9, 0.98))
            r_post = eval_tensor_set(model, iso_ids, iso_m, iso_lp, iso_ya, label_ids, lid_t)
            return get_lora_state(wrappers), r_post["preds_25"], removed_total, realized_rand_total

        def tx_dict(p0, p1):
            n = len(iso_ya)
            f2a = sum(int(a == f and b == ya) for a, b, ya, f in zip(p0, p1, iso_ya, iso_yf))
            a2f = sum(int(a == ya and b == f) for a, b, ya, f in zip(p0, p1, iso_ya, iso_yf))
            n_fat = sum(int(a == f) for a, f in zip(p0, iso_yf))
            return {"n": n, "n_pre_fat": n_fat, "fat_to_alg": f2a, "alg_to_fat": a2f, "net_recovery": (f2a - a2f) / n}

        if cons_steps > 0 and replay_logits is not None and replay_tok is not None:
            ckpt_pre_sleep = get_lora_state(wrappers)
            pass_seed = seed * 900 + meal_idx
            rng_s = np.random.default_rng(pass_seed)
            g_sleep = torch.Generator(device=device)
            g_sleep.manual_seed(pass_seed)
            n_rep = len(replay_prompts)
            shared_batches = [torch.randint(0, n_rep, (min(batch_size, n_rep),), generator=g_sleep, device=device) for _ in range(cons_steps)]
            r_pert_tok = None
            if lambda_inv > 0.0:
                choices = [None] + LABELS
                rpp_all = [render_prompt(replay_doms[i], *replay_tids[i], choices[int(rng_s.integers(0, len(choices)))]) for i in range(n_rep)]
                r_pert_tok = pretok_prompts(tokenizer, rpp_all, device)

            meta_state, post_preds, rem_e2, _ = run_sleep_pass(ckpt_pre_sleep, use_spectral=(tau_svd > 0.0), use_rand_energy=0.0, pass_wd=sleep_wd, pass_seed=pass_seed, shared_batches=shared_batches, r_pert_tok=r_pert_tok)
            total_opt_steps += cons_steps
            if arm_name == "META_SWALLOW":
                # Matched wd=sleep_wd in SLEEP_SHAM (pure spectral contrast, zero WD confound!)
                _, sham_preds, _, _ = run_sleep_pass(ckpt_pre_sleep, use_spectral=False, use_rand_energy=0.0, pass_wd=sleep_wd, pass_seed=pass_seed, shared_batches=shared_batches, r_pert_tok=r_pert_tok)
                _, rand_preds, _, real_rand_e2 = run_sleep_pass(ckpt_pre_sleep, use_spectral=False, use_rand_energy=rem_e2, pass_wd=sleep_wd, pass_seed=pass_seed, shared_batches=shared_batches, r_pert_tok=r_pert_tok)
                forked_sleep_contrast.append({
                    "dom": dom,
                    "meta_sleep": tx_dict(post_kd_preds, post_preds),
                    "sleep_sham_matched_wd": tx_dict(post_kd_preds, sham_preds),
                    "neg_rand_spectral_shrink": tx_dict(post_kd_preds, rand_preds),
                    "removed_frobenius_e2": round(rem_e2, 4),
                    "realized_rand_spectral_shrink_e2": round(real_rand_e2, 4),
                })
            set_lora_state(wrappers, meta_state)

        (m_ids, m_m, m_lp), m_ys = eval_cache["per_dom"][dom]["mask"]
        after_meal_mask[dom] = eval_tensor_set(model, m_ids, m_m, m_lp, m_ys, label_ids, lid_t)["acc_25"]

    hs = set(splits["heldout_test"])
    for tid, qts in audit_ledger.items():
        assert len(qts & hs) == 0, f"G0 VIOLATION: Teacher {tid} queried HELDOUT!"
        for d in range(N_DOMAINS):
            if d != tid:
                assert len(qts & set(splits["e_isolated"][d])) == 0, f"G0 VIOLATION: Teacher {tid} queried E_ISOLATED_{d}!"

    ev = eval_llm_full(model, eval_cache, label_ids, lid_t)
    first_two = domain_order[:2]
    forgetting = float(np.mean([after_meal_mask[d] - ev["per_dom"][d]["mask"] for d in first_two]))
    imm_plasticity = float(np.mean([after_meal_mask[d] for d in domain_order]))
    return {
        "arm": arm_name,
        "domain_order": domain_order,
        "eval": ev,
        "erank": compute_lora_erank(wrappers),
        "forgetting_mask": forgetting,
        "immediate_plasticity_mask": imm_plasticity,
        "after_meal_mask": after_meal_mask,
        "mean_R_E": float(np.mean(re_ratios)) if re_ratios else None,
        "forked_sleep_contrast": forked_sleep_contrast,
        "teacher_queries": q_count,
        "total_opt_steps": total_opt_steps,
        "wall_sec": round(time.time() - t0, 2),
        "n_trainable_params": sum(p.numel() for p in lora_params(wrappers)),
    }


def run_llm_seed(
    seed: int, model_name: str, resolved_path: str, device: torch.device, regime: str = "conflicting",
    r: int = 4, replay_weight: float = 1.0,
    prey_steps: int = 550, prey_lr: float = 8e-4, kd_steps: int = 200, cons_steps: int = 60,
    lr: float = 6e-4, tau_svd: float = 0.012, k_cue: int = 1, cue_rel: float = 0.85, batch_size: int = 64,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    set_all_seeds(seed)
    domain_order = SEED_ORDERS.get(seed, [0, 1, 2])
    tokenizer = AutoTokenizer.from_pretrained(resolved_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    label_ids = verify_single_token_labels(tokenizer)
    lid_t = torch.tensor(label_ids, dtype=torch.long, device=device)

    model = AutoModelForCausalLM.from_pretrained(resolved_path, dtype=torch.bfloat16).to(device)
    wrappers = inject_lora(model, r=r, alpha=float(2 * r))
    base_state = get_lora_state(wrappers)
    n_trainable = sum(p.numel() for p in lora_params(wrappers))

    splits = build_z5_splits(seed, regime=regime)
    eval_cache = build_eval_cache(tokenizer, splits, device)
    base_eval = eval_llm_full(model, eval_cache, label_ids, lid_t)

    prey_states = []
    prey_results = {}
    for d in range(N_DOMAINS):
        tp = time.time()
        set_all_seeds(seed * 10 + d)
        set_lora_state(wrappers, base_state)
        rng_d = np.random.default_rng(seed * 10 + d)
        ps, ys, _, _, _ = make_prey_prompts(splits, d, k_cue, cue_rel, rng_d)
        p_ids, p_mask, p_lp = pretok_prompts(tokenizer, ps, device)
        y_t = lid_t[torch.tensor(ys, dtype=torch.long, device=device)]
        n_tr = len(ys)

        model.train()
        opt = torch.optim.AdamW(lora_params(wrappers), lr=prey_lr, weight_decay=0.05, betas=(0.9, 0.98))
        for _step in range(prey_steps):
            bidx = torch.randint(0, n_tr, (min(batch_size, n_tr),), device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(last_token_logits(model, p_ids[bidx], p_mask[bidx], p_lp[bidx]), y_t[bidx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params(wrappers), 1.5)
            opt.step()
        st = get_lora_state(wrappers)
        prey_states.append(st)
        ev_d = eval_llm_full(model, eval_cache, label_ids, lid_t)
        pd = ev_d["per_dom"][d]
        prey_results[f"PREY_{d+1}"] = {
            "own_dom_mask": pd["mask"],
            "own_dom_mask_full": pd["mask_full"],
            "own_dom_flip": pd["flip"],
            "own_dom_aligned": pd["aligned"],
            "own_dom_fat_mem_mask": 0.5 * (pd["iso_fat"] + pd["cor_fat"]),
            "own_dom_unseen": pd["unseen"],
            "erank": compute_lora_erank(wrappers),
            "wall_sec": round(time.time() - tp, 1),
        }
        pr = prey_results[f"PREY_{d+1}"]
        print(
            f"  [R144B s={seed} PREY_{d+1}] mask={pr['own_dom_mask']:.3f}/{pr['own_dom_mask_full']:.3f} "
            f"align={pr['own_dom_aligned']:.3f} flip={pr['own_dom_flip']:.3f} fat={pr['own_dom_fat_mem_mask']:.3f} "
            f"unseen={pr['own_dom_unseen']:.3f} ({pr['wall_sec']}s)",
            flush=True,
        )

    g1_mask = float(np.mean([prey_results[f"PREY_{d+1}"]["own_dom_mask"] for d in range(N_DOMAINS)]))
    g1_gap = float(np.mean([prey_results[f"PREY_{d+1}"]["own_dom_aligned"] - prey_results[f"PREY_{d+1}"]["own_dom_flip"] for d in range(N_DOMAINS)]))
    g1_fat = float(np.mean([prey_results[f"PREY_{d+1}"]["own_dom_fat_mem_mask"] for d in range(N_DOMAINS)]))
    g1_pass = (0.40 <= g1_mask <= 0.85) and (g1_gap >= 0.25) and (g1_fat >= 0.80)
    print(f"  [R144B s={seed} order={domain_order} G1_CHECK] pass={g1_pass} mean_mask={g1_mask:.3f} gap={g1_gap:.3f} fat={g1_fat:.3f}", flush=True)

    merge_results = {}
    for mname in ("LORA_SOUP", "TIES_LORA", "OPCM_LORA"):
        ms = merge_lora_effective(wrappers, base_state, prey_states, mname)
        set_lora_state(wrappers, ms)
        ev_m = eval_llm_full(model, eval_cache, label_ids, lid_t)
        merge_results[mname] = {"eval": ev_m, "erank": compute_lora_erank(wrappers)}
        print(f"  [R144B s={seed} {mname}] M={ev_m['mask']:.3f} F={ev_m['flip']:.3f} U={ev_m['unseen_template_mask']:.3f}", flush=True)

    # 7 Strictly Matched Arms (ALL 780 main-trajectory opt steps, exact single-factor contrasts):
    #   H_replay:       REPLAY_INV_WD_MATCHED - SEQ_KD_INV_WD (pure uniform replay, bit-identical online minibatches)
    #   H_sleep_nospec: ABL_NO_SPECTRAL - NO_SLEEP_NO_SPECTRAL_MATCHED (pure offline sleep WITHOUT SVD confound!)
    #   H_sleep_spec:   META_SWALLOW - ABL_NO_SLEEP_MATCHED (pure offline sleep WITH SVD)
    #   H_svd:          META_SWALLOW - ABL_NO_SPECTRAL (pure gauge-invariant QR-SVD)
    arm_cfgs = {
        "NAIVE_SEQ_KD_WD": dict(use_replay=False, replay_weight=replay_weight, probe_mode="uniform", lambda_inv=0.0, kd_steps=kd_steps, extra_online_steps=cons_steps, cons_steps=0, tau_svd=0.0, wd=0.40, lr=lr, batch_size=batch_size),
        "SEQ_KD_INV_WD": dict(use_replay=False, replay_weight=replay_weight, probe_mode="uniform", lambda_inv=4.0, kd_steps=kd_steps, extra_online_steps=cons_steps, cons_steps=0, tau_svd=0.0, wd=0.40, lr=lr, batch_size=batch_size),
        "REPLAY_INV_WD_MATCHED": dict(use_replay=True, replay_weight=replay_weight, replay_filter="uniform", probe_mode="uniform", lambda_inv=4.0, kd_steps=kd_steps, extra_online_steps=cons_steps, cons_steps=0, tau_svd=0.0, wd=0.40, lr=lr, batch_size=batch_size),
        "NO_SLEEP_NO_SPECTRAL_MATCHED": dict(use_replay=True, replay_weight=replay_weight, replay_filter="consistency", probe_mode="consistency_gap", lambda_inv=4.0, kd_steps=kd_steps, extra_online_steps=cons_steps, cons_steps=0, tau_svd=0.0, wd=0.40, lr=lr, batch_size=batch_size),
        "ABL_NO_SLEEP_MATCHED": dict(use_replay=True, replay_weight=replay_weight, replay_filter="consistency", probe_mode="consistency_gap", lambda_inv=4.0, kd_steps=kd_steps, extra_online_steps=cons_steps, cons_steps=0, tau_svd=tau_svd, wd=0.40, lr=lr, batch_size=batch_size),
        "ABL_NO_SPECTRAL": dict(use_replay=True, replay_weight=replay_weight, replay_filter="consistency", probe_mode="consistency_gap", lambda_inv=4.0, kd_steps=kd_steps, extra_online_steps=0, cons_steps=cons_steps, tau_svd=0.0, wd=0.40, sleep_wd=0.40, lr=lr, batch_size=batch_size),
        "META_SWALLOW": dict(use_replay=True, replay_weight=replay_weight, replay_filter="consistency", probe_mode="consistency_gap", lambda_inv=4.0, kd_steps=kd_steps, extra_online_steps=0, cons_steps=cons_steps, tau_svd=tau_svd, wd=0.40, sleep_wd=0.40, lr=lr, batch_size=batch_size),
    }

    arm_results = {}
    for aname, acfg in arm_cfgs.items():
        ar = run_llm_swallow_arm(
            aname, model, wrappers, base_state, prey_states, tokenizer, splits, eval_cache, label_ids, lid_t,
            k_cue, cue_rel, device, seed, domain_order, acfg,
        )
        arm_results[aname] = ar
        e = ar["eval"]
        print(
            f"  [R144B s={seed} {aname}] M={e['mask']:.3f}/{e['mask_full']:.3f} F={e['flip']:.3f} U={e['unseen_template_mask']:.3f} "
            f"isoA={e['iso_alg']:.3f} forg={ar['forgetting_mask']:+.3f} imm={ar['immediate_plasticity_mask']:.3f} ({ar['wall_sec']:.0f}s)",
            flush=True,
        )

    return {
        "seed": seed, "regime": regime, "domain_order": domain_order, "model_name": model_name, "lora_r": r,
        "replay_weight": replay_weight, "n_trainable_params": n_trainable,
        "rule_pairwise_agreement": splits["rule_pairwise_agreement"],
        "hyperparams": dict(regime=regime, lora_r=r, replay_weight=replay_weight, prey_steps=prey_steps, prey_lr=prey_lr, kd_steps=kd_steps, cons_steps=cons_steps, lr=lr, tau_svd=tau_svd, k_cue=k_cue, cue_rel=cue_rel, batch_size=batch_size),
        "g1_calibration": {"mean_prey_mask": g1_mask, "mean_align_minus_flip": g1_gap, "mean_fat_mem_mask": g1_fat, "g1_pass": g1_pass},
        "base_zero_shot": base_eval, "preys": prey_results, "merges": merge_results, "arms": arm_results,
        "wall_sec": round(time.time() - t0, 2),
    }


def run_cpu_unit_test() -> int:
    splits = build_z5_splits(999)
    assert len(splits["heldout_test"]) == 175 and len(splits["global_train"]) == 450
    base = nn.Linear(64, 48, bias=False)
    w = FixedRankLoRALinear(base, r=4, alpha=8.0)
    nn.init.normal_(w.lora_A, std=0.2)
    nn.init.normal_(w.lora_B, std=0.2)
    dw_orig = w.effective_delta_w().clone()
    S = torch.eye(4) + 0.3 * torch.randn(4, 4)
    w2 = copy.deepcopy(w)
    with torch.no_grad():
        w2.lora_B.copy_(w.lora_B @ S)
        w2.lora_A.copy_(torch.linalg.solve(S, w.lora_A))
    assert torch.allclose(dw_orig, w2.effective_delta_w(), atol=1e-5)
    e1 = proximal_lora_svd_([w], tau=0.05)
    e2 = proximal_lora_svd_([w2], tau=0.05)
    assert abs(e1 - e2) < 1e-4
    g_err = (w.effective_delta_w() - w2.effective_delta_w()).abs().max().item()
    assert g_err < 1e-4
    r_e2 = matched_energy_random_perturb_([w], e1, seed=42)
    assert r_e2 >= 0.0
    print(f"R144B_CPU_TEST_OK z5_conflict_agree={splits['rule_pairwise_agreement']} gauge_err={g_err:.2e} rand_e2={r_e2:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu_test", "gpu"], required=True)
    ap.add_argument("--out", default="/mnt/workspace/r144b_conflict_r4_raw.json")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--regime", choices=["conflicting", "shared"], default="conflicting")
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--cal-only", action="store_true")
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--prey-steps", type=int, default=550)
    ap.add_argument("--prey-lr", type=float, default=8e-4)
    ap.add_argument("--kd-steps", type=int, default=200)
    ap.add_argument("--cons-steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--tau-svd", type=float, default=0.012)
    ap.add_argument("--k-cue", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    if args.mode == "cpu_test":
        return run_cpu_unit_test()

    if not torch.cuda.is_available():
        raise RuntimeError("ABORT: No GPU available")
    dev = torch.device("cuda")
    resolved_path = resolve_model_path(args.model)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else ([999] if args.cal_only else [1441, 1442, 1443])

    out_data: dict[str, Any] = {
        "protocol": PROTOCOL_VERSION,
        "regime": args.regime,
        "replay_weight": args.replay_weight,
        "script_sha256": script_sha,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "resolved_path": resolved_path,
        "lora_r": args.lora_r,
        "gpu": torch.cuda.get_device_name(0),
        "hip_version": getattr(torch.version, "hip", None),
        "preregistered_contrasts": {
            "H_conflict_replay_reversal": "With matched replay_weight=1.0, compare REPLAY_INV_WD_MATCHED vs SEQ_KD_INV_WD on MASK & forgetting across 3 balanced seeds (run both r=16 and r=4 to isolate rule conflict vs capacity!)",
            "H_sleep_nospec_pure": "ABL_NO_SPECTRAL - NO_SLEEP_NO_SPECTRAL_MATCHED (pure offline sleep WITHOUT SVD confound; exact 780 steps)",
            "H_sleep_spec_pure": "META_SWALLOW - ABL_NO_SLEEP_MATCHED (pure offline sleep WITH SVD; exact 780 steps)",
            "H_svd_pure": "META_SWALLOW - ABL_NO_SPECTRAL (pure gauge-invariant QR-SVD)",
            "H_merge": "Sequential replay arms beat max(LORA_SOUP, TIES_LORA, OPCM_LORA) by >= +30 pp MASK on 3/3 seeds",
            "note_cor_alg": "In conflicting regime, cor_alg measures rule-generalization recovery (no cross-domain clean teacher exists for e_correctable).",
        },
        "runs": [],
    }
    t_all = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        res = run_llm_seed(
            s, args.model, resolved_path, dev, regime=args.regime, r=args.lora_r, replay_weight=args.replay_weight,
            prey_steps=args.prey_steps, prey_lr=args.prey_lr,
            kd_steps=args.kd_steps, cons_steps=args.cons_steps,
            lr=args.lr, tau_svd=args.tau_svd, k_cue=args.k_cue, batch_size=args.batch_size,
        )
        out_data["runs"].append(res)
        out_data["total_wall_sec"] = round(time.time() - t_all, 2)
        out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        print(f"[R144B s={s}] SAVED incremental checkpoint -> {out_p} (wall={res['wall_sec']}s)", flush=True)
    print(f"R144B_DONE total_wall={out_data['total_wall_sec']}s sha256={hashlib.sha256(out_p.read_bytes()).hexdigest()[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
