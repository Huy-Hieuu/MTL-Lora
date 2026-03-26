"""
Simple inference test for all adapter types in MTL-LoRA.
Uses GPT-2 (small, no auth needed) as the base model to verify
that each adapter implementation works correctly end-to-end.

No trained checkpoints required — this tests with randomly initialized adapters.
"""

import sys
import os
import torch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# Import adapters directly to avoid src/__init__.py which loads the custom LLaMA
# model (incompatible with newer transformers)
import importlib
_base = importlib.import_module("src.adapter.base")
_lora = importlib.import_module("src.adapter.lora")
_dora = importlib.import_module("src.adapter.dora")
_mlora = importlib.import_module("src.adapter.mlora")
_multilora = importlib.import_module("src.adapter.multilora")
_moelora = importlib.import_module("src.adapter.moelora")

LoRALinear = _lora.LoRALinear
DoRALinear = _dora.DoRALinear
mLoRALinear = _mlora.mLoRALinear
mLoRAMergedLinear = _mlora.mLoRAMergedLinear
MultiLoRALinear = _multilora.MultiLoRALinear
MMOELoraLinear = _moelora.MMOELoraLinear
from functools import partial
import torch.nn as nn

ADAPTER_MAPPING = {
    "mlora": mLoRALinear,
    "multilora": MultiLoRALinear,
    "moelora": MMOELoraLinear,
    "dora": DoRALinear,
    "lora": LoRALinear,
}


def get_linear_dims(module):
    """Get (in_features, out_features) from nn.Linear or transformers Conv1D."""
    if hasattr(module, "in_features"):
        return module.in_features, module.out_features
    # transformers Conv1D: weight is (in, out), nf=out, nx=in (stored transposed vs nn.Linear)
    if hasattr(module, "nf"):
        return module.weight.shape[0], module.nf
    raise ValueError(f"Cannot determine dims for {type(module)}")


def conv1d_to_linear_state_dict(module):
    """Convert Conv1D weight to nn.Linear format (transpose)."""
    sd = {}
    sd["weight"] = module.weight.data.T  # Conv1D: (in, out) -> Linear: (out, in)
    if module.bias is not None:
        sd["bias"] = module.bias.data
    return sd


def wrap_model(model, target_layer, adapter_config):
    """Replace target linear layers with adapter layers."""
    adapter_type = adapter_config.pop("type", "").lower()
    adapter_class = ADAPTER_MAPPING[adapter_type]
    adapter_impl = partial(adapter_class, **adapter_config)

    key_list = [key for key, _ in model.named_modules()]
    for key in key_list:
        if any(layer in key for layer in target_layer):
            parent = model.get_submodule(".".join(key.split(".")[:-1]))
            target_name = key.split(".")[-1]
            target = model.get_submodule(key)
            if isinstance(parent, adapter_class):
                continue
            in_f, out_f = get_linear_dims(target)
            adapter_module = adapter_impl(
                in_features=in_f,
                out_features=out_f,
            )
            adapter_module.to(device=model.device, dtype=model.dtype)
            # Handle Conv1D -> Linear weight conversion
            if hasattr(target, "nf"):
                sd = conv1d_to_linear_state_dict(target)
            else:
                sd = target.state_dict()
            adapter_module.load_state_dict(sd, strict=False)
            setattr(parent, target_name, adapter_module)
    return model

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ── Load base model (GPT-2 small, ~124M params) ──────────────────────────────
MODEL_NAME = "gpt2"
print(f"\nLoading base model: {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# Test prompt
PROMPT = "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nWhat is the capital of France?\n\n### Response:\n"


def test_adapter(adapter_name, adapter_config, needs_lambda_index=False):
    """Load base model, wrap with adapter, run generation."""
    print(f"\n{'='*60}")
    print(f"Testing adapter: {adapter_name}")
    print(f"{'='*60}")

    # Fresh model each time
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
    ).to(device)

    # Target modules for GPT-2: c_attn is the combined QKV projection, c_proj is output
    target_modules = ["c_attn", "c_proj"]

    # Wrap model with adapter
    config = dict(adapter_config)  # copy
    model = wrap_model(model, target_modules, config)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable (adapter) params: {trainable_params:,}")

    model.eval()

    # Tokenize
    inputs = tokenizer(PROMPT, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(device)

    # Generate
    gen_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=30,
        temperature=1.0,
    )

    print(f"Input shape: {input_ids.shape}")

    with torch.no_grad():
        if needs_lambda_index:
            # For mlora/moelora: pass task index (e.g., task 0)
            lambda_index = torch.zeros(input_ids.shape[0], dtype=torch.long, device=device)
            output = model.generate(
                input_ids=input_ids,
                generation_config=gen_config,
                lambda_index=lambda_index,
                use_cache=False,
            )
        else:
            output = model.generate(
                input_ids=input_ids,
                generation_config=gen_config,
            )

    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    # Extract response part
    if "### Response:" in generated_text:
        response = generated_text.split("### Response:")[-1].strip()
    else:
        response = generated_text

    print(f"Generated response: {response[:200]}")
    print(f"[OK] {adapter_name} adapter works!")
    return True


# ── Test each adapter ─────────────────────────────────────────────────────────

results = {}

# 1. Standard LoRA
try:
    results["lora"] = test_adapter("lora", {
        "type": "lora",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
    })
except Exception as e:
    print(f"[FAIL] lora: {e}")
    results["lora"] = False

# 2. DoRA
try:
    results["dora"] = test_adapter("dora", {
        "type": "dora",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "merge_weights": False,
        "Wdecompose": False,
        "dora_simple": True,
    })
except Exception as e:
    print(f"[FAIL] dora: {e}")
    results["dora"] = False

# 3. MultiLoRA
try:
    results["multilora"] = test_adapter("multilora", {
        "type": "multilora",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_num": 3,
    })
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"[FAIL] multilora: {e}")
    results["multilora"] = False

# 4. MTL-LoRA (mLoRA) — needs lambda_index but GPT-2 model.generate() won't pass it
#    So we test forward pass directly instead of generation
print(f"\n{'='*60}")
print("Testing adapter: mlora (forward pass only)")
print(f"{'='*60}")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(device)
    target_modules = ["c_attn", "c_proj"]
    mlora_config = {
        "type": "mlora",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lambda_num": 8,
        "B_num": 3,
        "B_scale": 0.1,
        "diagonal_format": False,
    }
    model = wrap_model(model, target_modules, mlora_config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable (adapter) params: {trainable_params:,}")

    model.eval()
    inputs = tokenizer(PROMPT, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(device)

    # Test forward pass with lambda_index
    lambda_index = torch.zeros(input_ids.shape[0], dtype=torch.long, device=device)

    # Get embeddings and run through transformer manually to verify adapter works
    with torch.no_grad():
        # Test that the adapter layers accept lambda_index
        from src.adapter.mlora import mLoRALinear
        for name, module in model.named_modules():
            if isinstance(module, mLoRALinear):
                # Create a test input matching the module's in_features
                test_input = torch.randn(1, 10, module.in_features, device=device)
                test_lambda = torch.zeros(1, dtype=torch.long, device=device)
                out = module(test_input, test_lambda)
                print(f"  Layer {name}: input {test_input.shape} -> output {out.shape}")
                break  # just test one layer

    # Test all 8 task indices
    print("\nTesting all task indices (0-7):")
    from src.adapter.mlora import mLoRALinear
    test_module = None
    for name, module in model.named_modules():
        if isinstance(module, mLoRALinear):
            test_module = module
            break

    if test_module:
        test_input = torch.randn(1, 5, test_module.in_features, device=device)
        for task_id in range(8):
            test_lambda = torch.tensor([task_id], dtype=torch.long, device=device)
            out = test_module(test_input, test_lambda)
            print(f"  Task {task_id}: output norm = {out.norm().item():.4f}")

    print("[OK] mlora adapter works!")
    results["mlora"] = True
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"[FAIL] mlora: {e}")
    results["mlora"] = False

# 5. MoE-LoRA — also needs lambda_index, test forward pass
print(f"\n{'='*60}")
print("Testing adapter: moelora (forward pass only)")
print(f"{'='*60}")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(device)
    target_modules = ["c_attn", "c_proj"]
    moelora_config = {
        "type": "moelora",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "expert_num": 4,
        "task_num": 8,
        "task_embedding_dim": 64,
    }
    model = wrap_model(model, target_modules, moelora_config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable (adapter) params: {trainable_params:,}")

    model.eval()

    from src.adapter.moelora import MMOELoraLinear
    for name, module in model.named_modules():
        if isinstance(module, MMOELoraLinear):
            test_input = torch.randn(1, 10, module.in_features, device=device)
            test_lambda = torch.zeros(1, dtype=torch.long, device=device)
            out = module(test_input, test_lambda)
            print(f"  Layer {name}: input {test_input.shape} -> output {out.shape}")
            break

    # Test different task indices
    print("\nTesting task indices (0-7):")
    test_module = None
    for name, module in model.named_modules():
        if isinstance(module, MMOELoraLinear):
            test_module = module
            break

    if test_module:
        test_input = torch.randn(1, 5, test_module.in_features, device=device)
        for task_id in range(8):
            test_lambda = torch.tensor([task_id], dtype=torch.long, device=device)
            out = test_module(test_input, test_lambda)
            print(f"  Task {task_id}: output norm = {out.norm().item():.4f}")

    print("[OK] moelora adapter works!")
    results["moelora"] = True
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"[FAIL] moelora: {e}")
    results["moelora"] = False

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
for name, passed in results.items():
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}")

all_passed = all(results.values())
print(f"\n{'All adapters passed!' if all_passed else 'Some adapters failed.'}")
sys.exit(0 if all_passed else 1)
