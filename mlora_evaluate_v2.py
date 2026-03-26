"""MTL-LoRA evaluation compatible with transformers 5.x.

Uses standard transformers LlamaForCausalLM + adapter wrapping.
The adapter's lambda_index defaults to 0 (task_id=0 for boolq) when not
explicitly passed through the standard attention code path.
"""

import argparse
import ast
import copy
import json
import os
import re

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.utils import wrap_model

task_name_to_id = {
    "boolq": 0,
    "piqa": 1,
    "social_i_qa": 2,
    "hellaswag": 3,
    "winogrande": 4,
    "ARC-Challenge": 5,
    "ARC-Easy": 6,
    "openbookqa": 7,
}

device = "cuda" if torch.cuda.is_available() else "cpu"


def generate_prompt(instruction, input=None):
    if input:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

                ### Instruction:
                {instruction}

                ### Input:
                {input}

                ### Response:
                """
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

                ### Instruction:
                {instruction}

                ### Response:
                """


def extract_answer(dataset, sentence):
    sentence_ = sentence.strip()
    if dataset == "boolq":
        pred = re.findall(r"true|false", sentence_)
        return pred[0] if pred else ""
    elif dataset == "piqa":
        pred = re.findall(r"solution1|solution2", sentence_)
        return pred[0] if pred else ""
    elif dataset in ["social_i_qa", "ARC-Challenge", "ARC-Easy", "openbookqa"]:
        pred = re.findall(r"answer1|answer2|answer3|answer4|answer5", sentence_)
        if not pred:
            pred = re.findall(r"1|2|3|4", sentence_)
        return pred[0] if pred else ""
    elif dataset == "hellaswag":
        pred = re.findall(r"ending1|ending2|ending3|ending4", sentence_)
        return pred[0] if pred else ""
    elif dataset == "winogrande":
        pred = re.findall(r"option1|option2", sentence_)
        return pred[0] if pred else ""
    return ""


def load_data(dataset_name):
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", dataset_name, "test.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Cannot find dataset: {file_path}")
    return json.load(open(file_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(task_name_to_id.keys()))
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--lora_weights", required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lora_target_modules", type=ast.literal_eval, required=True)
    parser.add_argument("--lora_r", type=int, required=True)
    parser.add_argument("--lora_alpha", type=int, required=True)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lambda_num", type=int, default=8)
    parser.add_argument("--num_B", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()

    # Load model using STANDARD transformers (not custom)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Wrap with MTL-LoRA adapter
    mlora_config = {
        "type": "mlora",
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lambda_num": args.lambda_num,
        "B_num": args.num_B,
        "B_scale": args.temperature,
        "diagonal_format": False,
    }
    model = wrap_model(model, args.lora_target_modules, mlora_config)

    # Load trained weights
    state_dict = torch.load(args.lora_weights, map_location="cpu")
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    msg = model.load_state_dict(state_dict, strict=False)
    assert len(msg.unexpected_keys) == 0, f"Unexpected keys: {msg.unexpected_keys}"

    model.to(torch.bfloat16)
    model.eval()

    # Load eval data
    dataset = load_data(args.dataset)
    save_file = f"experiment/{args.model}-{args.adapter}-{args.dataset}.json"
    os.makedirs("experiment", exist_ok=True)

    total = len(dataset)
    correct = 0
    output_data = []
    pbar = tqdm(total=total)

    for idx, data in enumerate(dataset):
        instruction = data.get("instruction")
        prompt = generate_prompt(instruction)
        inputs = tokenizer(prompt, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        with torch.no_grad():
            generation_output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=32,
                do_sample=False,
                use_cache=True,
            )
        output_text = tokenizer.decode(generation_output[0], skip_special_tokens=True)
        output_text = output_text.split("### Response:")[-1].strip()

        label = data.get("answer")
        predict = extract_answer(args.dataset, output_text)
        flag = label == predict or (predict in label and predict != "")
        if flag:
            correct += 1

        new_data = copy.deepcopy(data)
        new_data["output_pred"] = output_text
        new_data["pred"] = predict
        new_data["flag"] = flag
        output_data.append(new_data)

        current = idx + 1
        if current % 100 == 0 or current == total:
            print(f"test:{current}/{total} | accuracy {correct}  {correct / current:.4f}")
            with open(save_file, "w") as f:
                json.dump(output_data, f, indent=4)

        pbar.update(1)

    pbar.close()
    with open(save_file, "w") as f:
        json.dump(output_data, f, indent=4)
    print(f"\ntest finished: {correct}/{total} = {correct/total:.4f}")


if __name__ == "__main__":
    main()
