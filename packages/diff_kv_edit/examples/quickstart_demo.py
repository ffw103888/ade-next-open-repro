"""
Standalone Quickstart Demo for `diff_kv_edit` (v3.0.0) — Zero external framework dependencies.
Demonstrates O(1) variable-length update, zero-forward-pass deletion, and 66.7% linear-state pruning
on a real Hugging Face Hybrid LLM (e.g., Qwen/Qwen3.5-27B or Qwen/Qwen3.5-9B).
"""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from diff_kv_edit import edit_kv_cache_varlen_o1, delete_kv_span_o1, prune_linear_states_o1

MODEL_ID = "Qwen/Qwen3.5-27B"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa").eval()
device = next(model.parameters()).device

# 1. Build a ~10K-token multi-file Python repository (64 files)
files = [f"# FILE: mod_{i:02d}.py\nLIMIT_{i} = {100 + i}\ndef calc_{i}(x): return x + LIMIT_{i}\n" * 4 for i in range(60)]
files.insert(10, "# FILE: pricing.py\nBASE_FEE_USD = 120\n")
files.insert(12, "# FILE: legacy_v1.py\nLEGACY_TOKEN = 'OLD-SECRET-999'\n")
files.append("# FILE: billing.py\nfrom pricing import BASE_FEE_USD\nSURCHARGE_USD = 35\ndef total_usd(): return BASE_FEE_USD + SURCHARGE_USD\n")

header = "Repository:\n"
doc_ids, spans = tokenizer.encode(header, add_special_tokens=False), []
for f in files:
    s = len(doc_ids)
    doc_ids.extend(tokenizer.encode(f + "\n", add_special_tokens=False))
    spans.append((s, len(doc_ids)))

def ask(cache, q: str) -> str:
    q_ids = tokenizer.encode(f"\nQuestion: {q}\nReply with ONLY the exact short value (or 'Not mentioned'): ", add_special_tokens=False)
    c = cache
    with torch.no_grad():
        out = model(input_ids=torch.tensor([q_ids], device=device), past_key_values=c, use_cache=True)
        toks, c = [int(out.logits[0, -1].argmax())], out.past_key_values
        for _ in range(12):
            if toks[-1] == tokenizer.eos_token_id: break
            out = model(input_ids=torch.tensor([[toks[-1]]], device=device), past_key_values=c, use_cache=True)
            toks.append(int(out.logits[0, -1].argmax())); c = out.past_key_values
    return tokenizer.decode(toks, skip_special_tokens=True).strip().splitlines()[0]

# 2. Full initial prefill
torch.cuda.synchronize(); t0 = time.perf_counter()
with torch.no_grad():
    base_cache = model(input_ids=torch.tensor([doc_ids], device=device), use_cache=True).past_key_values
torch.cuda.synchronize(); prefill_ms = (time.perf_counter() - t0) * 1000

# 3. O(1) variable-length edit on pricing.py (120 -> 450, without recomputing billing.py!) + 66.7% state prune
p_s, p_e = spans[10]
new_pricing_ids = tokenizer.encode("# FILE: pricing.py\n# Q4 enterprise update\nBASE_FEE_USD = 450\n\n", add_special_tokens=False)
torch.cuda.synchronize(); t0 = time.perf_counter()
edited_cache = edit_kv_cache_varlen_o1(model, base_cache, doc_ids, p_e - p_s, new_pricing_ids, p_s, device=device)
edited_cache = prune_linear_states_o1(edited_cache)
torch.cuda.synchronize(); edit_ms = (time.perf_counter() - t0) * 1000

# 4. Zero-forward-pass deletion of legacy_v1.py
l_s, l_e = spans[12]
torch.cuda.synchronize(); t0 = time.perf_counter()
deleted_cache = delete_kv_span_o1(base_cache, l_s, l_e - l_s, inv_freq=model.model.rotary_emb.inv_freq)
torch.cuda.synchronize(); del_ms = (time.perf_counter() - t0) * 1000

print(f"Context length : {len(doc_ids):,} tokens | Full prefill: {prefill_ms:.1f} ms")
print(f"O(1) Edit      : {edit_ms:.1f} ms ({prefill_ms/edit_ms:.1f}x faster) | billing.total_usd() -> {ask(edited_cache, 'What integer does billing.total_usd() return?')} (expected: 485)")
print(f"Zero-Fwd Delete: {del_ms:.2f} ms ({prefill_ms/del_ms:.1f}x faster) | LEGACY_TOKEN -> {ask(deleted_cache, 'What is LEGACY_TOKEN in legacy_v1.py?')} (expected: Not mentioned)")
