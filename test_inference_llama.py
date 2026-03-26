"""
Inference test for all MTL-LoRA adapter types using TinyLlama-1.1B.
Uses LLaMA-architecture model with the same target modules (q_proj, k_proj, v_proj, o_proj)
as the actual training scripts. Adapters have random (untrained) weights.
"""

import sys
import os
import importlib
import torch
from functools import partial
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import adapters directly to avoid src/__init__.py custom LLaMA import issue
_base = importlib.import_module("src.adapter.base")
_lora = importlib.import_module("src.adapter.lora")
_dora = importlib.import_module("src.adapter.dora")
_mlora = importlib.import_module("src.adapter.mlora")
_multilora = importlib.import_module("src.adapter.multilora")
_moelora = importlib.import_module("src.adapter.moelora")

LoRALinear = _lora.LoRALinear
DoRALinear = _dora.DoRALinear
mLoRALinear = _mlora.mLoRALinear
MultiLoRALinear = _multilora.MultiLoRALinear
MMOELoraLinear = _moelora.MMOELoraLinear

ADAPTER_MAPPING = {
    "lora": LoRALinear,
    "dora": DoRALinear,
    "mlora": mLoRALinear,
    "multilora": MultiLoRALinear,
    "moelora": MMOELoraLinear,
}

device = "cuda" if torch.cuda.is_available() else "cpu"

# ── Model config ──────────────────────────────────────────────────────────────
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # same as training scripts

# Prompt in the same format used by the commonsense reasoning evaluation
PROMPT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

                ### Instruction:
                Answer the following question: What is the capital of France? Choose from: answer1: London, answer2: Paris, answer3: Berlin, answer4: Madrid

                ### Response:
                """


def wrap_model(model, target_layer, adapter_config):
    """Replace target linear layers with adapter layers."""
    adapter_type = adapter_config.pop("type", "").lower()
    adapter_class = ADAPTER_MAPPING[adapter_type]
    adapter_impl = partial(adapter_class, **adapter_config)

    key_list = [key for key, _ in model.named_modules()]
    replaced = 0
    for key in key_list:
        if any(layer in key for layer in target_layer):
            parent = model.get_submodule(".".join(key.split(".")[:-1]))
            target_name = key.split(".")[-1]
            target = model.get_submodule(key)
            if isinstance(parent, adapter_class):
                continue
            adapter_module = adapter_impl(
                in_features=target.in_features,
                out_features=target.out_features,
            )
            adapter_module.to(device=target.weight.device, dtype=target.weight.dtype)
            adapter_module.load_state_dict(target.state_dict(), strict=False)
            setattr(parent, target_name, adapter_module)
            replaced += 1
    print(f"  Replaced {replaced} layers with {adapter_type} adapters")
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def generate_text(model, tokenizer, prompt, needs_lambda=False, task_id=0):
    """Generate text, handling both standard and task-aware adapters."""
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    gen_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=32,
        temperature=1.0,
        pad_token_id=tokenizer.eos_token_id,
    )

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_config,
            use_cache=not needs_lambda,  # cache doesn't work with lambda_index
        )

    text = tokenizer.decode(output[0], skip_special_tokens=True)
    if "### Response:" in text:
        return text.split("### Response:")[-1].strip()
    return text


def test_adapter_forward(model, adapter_class, task_ids=range(8)):
    """Test forward pass through adapter layers with different task IDs."""
    test_module = None
    module_name = None
    for name, module in model.named_modules():
        if isinstance(module, adapter_class):
            test_module = module
            module_name = name
            break

    if test_module is None:
        print("  [WARN] No adapter layers found!")
        return False

    test_input = torch.randn(1, 5, test_module.in_features, device=device, dtype=test_module.weight.dtype)
    print(f"  Testing layer: {module_name} ({test_module.in_features} -> {test_module.out_features})")

    norms = []
    for tid in task_ids:
        lambda_idx = torch.tensor([tid], dtype=torch.long, device=device)
        out = test_module(test_input, lambda_idx)
        norms.append(out.norm().item())
        print(f"    Task {tid}: output norm = {norms[-1]:.4f}")

    # Check that different tasks produce different outputs (with trained weights they would)
    unique_norms = len(set(f"{n:.4f}" for n in norms))
    if unique_norms == 1:
        print("  Note: All tasks produce same output (expected with untrained random weights)")
    else:
        print(f"  Different outputs across {unique_norms} task groups")
    return True


# ── Main ──────────────────────────────────────────────────────────────────────
print(f"Device: {device}")
print(f"Base model: {MODEL_NAME}")
print(f"Target modules: {TARGET_MODULES}")

# Load tokenizer once
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

results = {}

# ── 1. LoRA ───────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("1. STANDARD LoRA")
print(f"{'='*70}")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device)
    model = wrap_model(model, TARGET_MODULES, {
        "type": "lora", "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
    })
    total, trainable = count_params(model)
    print(f"  Total: {total:,} | Trainable: {trainable:,} ({100*trainable/total:.2f}%)")

    response = generate_text(model, tokenizer, PROMPT)
    print(f"  Response: {response[:150]}")
    print("  [PASS] LoRA")
    results["lora"] = True
    del model; torch.cuda.empty_cache()
except Exception as e:
    import traceback; traceback.print_exc()
    results["lora"] = False

# ── 2. DoRA ───────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("2. DoRA")
print(f"{'='*70}")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device)
    model = wrap_model(model, TARGET_MODULES, {
        "type": "dora", "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
        "merge_weights": False, "Wdecompose": False, "dora_simple": True,
    })
    total, trainable = count_params(model)
    print(f"  Total: {total:,} | Trainable: {trainable:,} ({100*trainable/total:.2f}%)")

    response = generate_text(model, tokenizer, PROMPT)
    print(f"  Response: {response[:150]}")
    print("  [PASS] DoRA")
    results["dora"] = True
    del model; torch.cuda.empty_cache()
except Exception as e:
    import traceback; traceback.print_exc()
    results["dora"] = False

# ── 3. MultiLoRA ──────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("3. MultiLoRA")
print(f"{'='*70}")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device)
    model = wrap_model(model, TARGET_MODULES, {
        "type": "multilora", "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
        "lora_num": 3,
    })
    total, trainable = count_params(model)
    print(f"  Total: {total:,} | Trainable: {trainable:,} ({100*trainable/total:.2f}%)")

    response = generate_text(model, tokenizer, PROMPT)
    print(f"  Response: {response[:150]}")
    print("  [PASS] MultiLoRA")
    results["multilora"] = True
    del model; torch.cuda.empty_cache()
except Exception as e:
    import traceback; traceback.print_exc()
    results["multilora"] = False

# ── 4. MTL-LoRA (mLoRA) ──────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("4. MTL-LoRA (mLoRA) — core contribution")
print(f"{'='*70}")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device)
    model = wrap_model(model, TARGET_MODULES, {
        "type": "mlora", "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
        "lambda_num": 8, "B_num": 3, "B_scale": 0.1, "diagonal_format": False,
    })
    total, trainable = count_params(model)
    print(f"  Total: {total:,} | Trainable: {trainable:,} ({100*trainable/total:.2f}%)")

    model.eval()
    print("\n  Forward pass test with all 8 task indices:")
    test_adapter_forward(model, mLoRALinear, task_ids=range(8))
    print("  [PASS] MTL-LoRA")
    results["mlora"] = True
    del model; torch.cuda.empty_cache()
except Exception as e:
    import traceback; traceback.print_exc()
    results["mlora"] = False

# ── 5. MoE-LoRA ──────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("5. MoE-LoRA")
print(f"{'='*70}")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device)
    model = wrap_model(model, TARGET_MODULES, {
        "type": "moelora", "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
        "expert_num": 4, "task_num": 8, "task_embedding_dim": 64,
    })
    total, trainable = count_params(model)
    print(f"  Total: {total:,} | Trainable: {trainable:,} ({100*trainable/total:.2f}%)")

    model.eval()
    print("\n  Forward pass test with all 8 task indices:")
    test_adapter_forward(model, MMOELoraLinear, task_ids=range(8))
    print("  [PASS] MoE-LoRA")
    results["moelora"] = True
    del model; torch.cuda.empty_cache()
except Exception as e:
    import traceback; traceback.print_exc()
    results["moelora"] = False

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("FINAL SUMMARY")
print(f"{'='*70}")
print(f"  Base model: {MODEL_NAME}")
print(f"  Target modules: {TARGET_MODULES}")
print(f"  Device: {device}")
print()
for name, passed in results.items():
    status = "PASS ✓" if passed else "FAIL ✗"
    print(f"  [{status}] {name}")

all_passed = all(results.values())
print(f"\n  {'All 5 adapters passed!' if all_passed else 'Some adapters failed.'}")
sys.exit(0 if all_passed else 1)
