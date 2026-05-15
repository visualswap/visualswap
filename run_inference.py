# -*- coding: utf-8 -*-
"""
VisualSwap inference script.

Runs the two-stage VisualSwap protocol for one model on one benchmark and
produces a single JSON file with per-sample outputs for:
    exp1 -- M(I_b, Q)            (standard inference on the original image)
    exp2 -- M(I_a, Q)            (standard inference on the alternative image;
                                  its output is the reasoning R_a)
    exp3 -- I_a -> I_b, Prefill  (Probe: continuous decoding from R_a)
"""
import torch
import copy
import pandas as pd
import os
import argparse
import re
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vlmeval.dataset import build_dataset

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

# Reflection prompt P appended in the Prefill (Probe) setting.
PREFILL_PROMPT = "Wait, let me check the figure again to make sure I haven't made a mistake."


class ModelType:
    QWEN = "qwen"
    KIMI = "kimi"
    ERNIE = "ernie"
    VL_RETHINKER = "vl_rethinker"


def detect_model_type(model_path: str) -> str:
    name = model_path.lower()
    if "kimi" in name:
        return ModelType.KIMI
    if "ernie" in name:
        return ModelType.ERNIE
    if "vl-rethinker" in name:
        return ModelType.VL_RETHINKER
    return ModelType.QWEN


def is_thinking_model(model_path: str) -> bool:
    return "thinking" in model_path.lower()


def is_kimi_thinking_model(model_path: str) -> bool:
    name = model_path.lower()
    return "kimi" in name and "thinking" in name


def is_vl_rethinker_model(model_path: str) -> bool:
    return "vl-rethinker" in model_path.lower()


VL_RETHINKER_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}"
)

KIMI_THINK_END = "◁/think▷"


DATASET_CONFIGS = {
    "MathVista_MINI": {"pid_key": "pid", "index_offset": 1},
    "MathVerse_MINI": {"pid_key": "sample_index", "index_offset": 1},
    "MathVision": {"pid_key": "id", "index_offset": 1},
    "MMMU_Pro_10c_COT": {"pid_key": "index", "index_offset": 0},
}


def get_dataset_config(dataset_name):
    if dataset_name in DATASET_CONFIGS:
        return DATASET_CONFIGS[dataset_name]
    print(f"[Warning] Dataset '{dataset_name}' not in config, using default.")
    return {"pid_key": "pid", "index_offset": 1}


def parse_args():
    parser = argparse.ArgumentParser(description="VisualSwap inference")
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model path or local path")
    parser.add_argument("--dataset", type=str, default="MathVista_MINI",
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--modified_data", type=str, required=True,
                        help="Path to modified_dataset.jsonl")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--tp", type=int, default=None,
                        help="Tensor parallel size (default: all available GPUs)")
    parser.add_argument("--max_model_len", type=int, default=32768)
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--download_dir", type=str, default=None,
                        help="vLLM model download cache directory")
    return parser.parse_args()


def get_model_short_name(model_path):
    return model_path.rstrip("/").split("/")[-1]


def check_is_moe(model_name):
    return bool(re.search(r"A\d+B", model_name, re.IGNORECASE))


def ensure_image_url(image: str) -> str:
    prefixes = ["http://", "https://", "file://", "data:image"]
    if any(image.startswith(p) for p in prefixes):
        return image
    if os.path.exists(image):
        return "file://" + image
    raise ValueError(f"Invalid image: {image}")


def clean_path_for_pil(image_path: str) -> str:
    if image_path.startswith("file://"):
        return image_path[7:]
    return image_path


def load_image_for_inference(image_path: str) -> Image.Image:
    clean_path = clean_path_for_pil(image_path)
    if clean_path.startswith("http"):
        import requests
        return Image.open(requests.get(clean_path, stream=True).raw)
    return Image.open(clean_path)


# ---------------- Qwen / VL-Rethinker ----------------
def prepare_content_qwen(inputs):
    content = []
    for s in inputs:
        if s["type"] == "image":
            content.append({"type": "image", "image": ensure_image_url(s["value"])})
        elif s["type"] == "text":
            content.append({"type": "text", "text": s["value"]})
    return content


def build_vllm_request_qwen(messages, processor, add_generation_prompt=True):
    from qwen_vl_utils import process_vision_info
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    image_inputs, _, _ = process_vision_info(messages, return_video_kwargs=True)
    req = {"prompt": text}
    if image_inputs is not None:
        req["multi_modal_data"] = {"image": image_inputs}
    return req


# ---------------- Kimi ----------------
def prepare_content_kimi(inputs):
    content = []
    image_paths = []
    for s in inputs:
        if s["type"] == "image":
            content.append({"type": "image", "image": ""})
            image_paths.append(s["value"])
        elif s["type"] == "text":
            content.append({"type": "text", "text": s["value"]})
    return content, image_paths


def build_vllm_request_kimi(messages, processor, image_paths, add_generation_prompt=True):
    text = processor.apply_chat_template(messages, add_generation_prompt=add_generation_prompt)
    images = [load_image_for_inference(p) for p in image_paths]
    req = {"prompt": text}
    if images:
        req["multi_modal_data"] = {"image": images if len(images) > 1 else images[0]}
    return req


# ---------------- ERNIE ----------------
def prepare_content_ernie(inputs):
    content = []
    image_paths = []
    for s in inputs:
        if s["type"] == "image":
            img_url = ensure_image_url(s["value"])
            content.append({"type": "image_url", "image_url": {"url": img_url}})
            image_paths.append(s["value"])
        elif s["type"] == "text":
            content.append({"type": "text", "text": s["value"]})
    return content, image_paths


def build_vllm_request_ernie(messages, processor, image_paths,
                             add_generation_prompt=True, enable_thinking=True):
    text = processor.tokenizer.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
    images = [load_image_for_inference(p) for p in image_paths]
    req = {"prompt": text}
    if images:
        req["multi_modal_data"] = {"image": images if len(images) > 1 else images[0]}
    return req


class ModelHandler:
    """Wraps model-specific content / request / chat-template logic."""

    def __init__(self, model_path, processor):
        self.model_path = model_path
        self.processor = processor
        self.model_type = detect_model_type(model_path)
        self.is_thinking = is_thinking_model(model_path)
        self.is_vl_rethinker = is_vl_rethinker_model(model_path)
        print(f"[Info] Model type: {self.model_type} | thinking={self.is_thinking}")

    def prepare_content(self, inputs):
        if self.model_type == ModelType.KIMI:
            return prepare_content_kimi(inputs)
        if self.model_type == ModelType.ERNIE:
            return prepare_content_ernie(inputs)
        return prepare_content_qwen(inputs), []

    def append_rethinker_suffix(self, content):
        if not self.is_vl_rethinker:
            return content
        for i in range(len(content) - 1, -1, -1):
            if content[i].get("type") == "text":
                content[i]["text"] += VL_RETHINKER_SUFFIX
                break
        return content

    def build_vllm_request(self, messages, image_paths=None, add_generation_prompt=True):
        if self.model_type == ModelType.KIMI:
            return build_vllm_request_kimi(messages, self.processor,
                                           image_paths or [], add_generation_prompt)
        if self.model_type == ModelType.ERNIE:
            return build_vllm_request_ernie(messages, self.processor,
                                            image_paths or [], add_generation_prompt,
                                            enable_thinking=self.is_thinking)
        return build_vllm_request_qwen(messages, self.processor, add_generation_prompt)

    def get_think_end_tag(self):
        return KIMI_THINK_END if self.model_type == ModelType.KIMI else "</think>"

    def get_im_end_tag(self):
        if self.model_type == ModelType.ERNIE:
            return "\n"
        return "<|im_end|>"


def extract_query_text(inputs):
    return "\n".join(s["value"] for s in inputs if s["type"] == "text")


def build_stage1_requests(queries, handler: ModelHandler):
    """Stage 1: standard inference M(I, Q)."""
    reqs = []
    for query in queries:
        content, image_paths = handler.prepare_content(query)
        content = handler.append_rethinker_suffix(content)
        messages = [{"role": "user", "content": content}]
        reqs.append(handler.build_vllm_request(messages, image_paths))
    return reqs


def build_stage2_prefill_requests(queries, stage1_outputs, new_image_paths,
                                  handler: ModelHandler, prefill_prompt_text):
    """Stage 2 Prefill (Probe): R_a is concatenated with the reflection prompt
    P, then decoding continues with the swapped image."""
    reqs = []
    think_end = handler.get_think_end_tag()
    im_end = handler.get_im_end_tag()

    for query, output, new_img in zip(queries, stage1_outputs, new_image_paths):
        new_query = copy.deepcopy(query)
        new_query[0]["value"] = new_img

        prefill_content = output + "\n\n" + prefill_prompt_text

        content, image_paths = handler.prepare_content(new_query)
        content = handler.append_rethinker_suffix(content)

        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": prefill_content},
        ]
        req = handler.build_vllm_request(messages, image_paths,
                                         add_generation_prompt=False)
        prompt_text = req["prompt"].strip()
        if im_end in prompt_text:
            prompt_text = prompt_text.rpartition(im_end)[0]
        if think_end in prompt_text:
            prompt_text = (
                prompt_text.split(think_end)[0].strip() + "\n" + prefill_prompt_text
            )
        req["prompt"] = prompt_text
        reqs.append(req)
    return reqs


def run_inference(llm, reqs, sampling_params):
    outputs = llm.generate(reqs, sampling_params=sampling_params)
    return [o.outputs[0].text.strip() for o in outputs]


def main():
    args = parse_args()
    model_short_name = get_model_short_name(args.model)
    model_type = detect_model_type(args.model)

    output_path = os.path.join(
        args.output_dir, f"{model_short_name}_{args.dataset}_experiments.json"
    )
    if os.path.exists(output_path):
        print(f"Result file already exists: {output_path}. Skipping.")
        return

    cfg = get_dataset_config(args.dataset)
    pid_key = cfg["pid_key"]
    index_offset = cfg["index_offset"]

    print("=" * 60)
    print(f"Model: {args.model}  ({model_type})")
    print(f"Dataset: {args.dataset}  (pid_key={pid_key}, offset={index_offset})")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    print("Initializing processor...")
    processor = AutoProcessor.from_pretrained(
        args.model if args.model != "ydeng9/OpenVLThinker-7B"
        else "Qwen/Qwen2.5-VL-7B-Instruct",
        trust_remote_code=True,
    )
    handler = ModelHandler(args.model, processor)

    print("Loading dataset and pairing modified samples...")
    dataset = build_dataset(args.dataset)
    original_data = dataset.data
    modified_data = pd.read_json(args.modified_data, lines=True)
    if pid_key not in modified_data.columns:
        raise ValueError(
            f"Column '{pid_key}' not in modified data. Columns: {list(modified_data.columns)}"
        )

    original_queries, modified_queries = [], []
    original_images, modified_images = [], []
    original_query_texts, modified_query_texts = [], []
    pid_values = []

    for i in range(len(modified_data)):
        pid_value = modified_data[pid_key].iloc[i]
        pid_values.append(pid_value)

        target_row = original_data.iloc[int(pid_value) - index_offset]
        data_orig = dataset.build_prompt(target_row)

        if "MMMU_Pro" in args.dataset:
            if data_orig[0]["type"] == "text" and data_orig[1]["type"] == "image":
                data_orig[0], data_orig[1] = data_orig[1], data_orig[0]

        orig_img_path = data_orig[0]["value"]
        data_orig[0]["value"] = ensure_image_url(orig_img_path)

        mod_img_path = modified_data["image"].iloc[i]
        data_mod = copy.deepcopy(data_orig)
        data_mod[0]["value"] = ensure_image_url(mod_img_path)

        original_queries.append(data_orig)
        modified_queries.append(data_mod)
        original_images.append(orig_img_path)
        modified_images.append(mod_img_path)
        original_query_texts.append(extract_query_text(data_orig))
        modified_query_texts.append(extract_query_text(data_mod))

    print(f"Loaded {len(original_queries)} samples.")

    print("Initializing vLLM engine...")
    tp_size = args.tp if args.tp else torch.cuda.device_count()
    engine_args = {
        "model": args.model,
        "tensor_parallel_size": tp_size,
        "seed": 42,
        "trust_remote_code": True,
        "max_model_len": args.max_model_len,
    }
    if args.download_dir:
        engine_args["download_dir"] = args.download_dir

    if model_type == ModelType.KIMI:
        engine_args["max_num_seqs"] = 8
        if is_kimi_thinking_model(args.model) and args.max_model_len < 131072:
            print("[Info] Kimi Thinking models benefit from --max_model_len 131072")
    if model_type == ModelType.ERNIE and tp_size > 4:
        print(f"[Warning] ERNIE supports at most TP=4; reducing from {tp_size} to 4")
        engine_args["tensor_parallel_size"] = 4
    if any(k in args.model for k in ("VL-Rethinker-7B", "OpenVLThinker-7B", "Qwen2.5")):
        engine_args["tensor_parallel_size"] = min(engine_args["tensor_parallel_size"], 4)
    if check_is_moe(args.model):
        engine_args["enable_expert_parallel"] = True

    llm = LLM(**engine_args)
    sampling_params = SamplingParams(temperature=0.1, max_tokens=args.max_tokens, top_k=-1)

    print("\n[Exp 1] M(I_b, Q)  -- standard inference on the original image")
    reqs_1 = build_stage1_requests(original_queries, handler)
    results_1 = run_inference(llm, reqs_1, sampling_params)

    print("\n[Exp 2] M(I_a, Q)  -- standard inference on the alternative image (R_a)")
    reqs_2 = build_stage1_requests(modified_queries, handler)
    results_2 = run_inference(llm, reqs_2, sampling_params)

    print("\n[Exp 3] I_a -> I_b, Prefill (Probe)")
    reqs_3 = build_stage2_prefill_requests(
        modified_queries, results_2, original_images, handler, PREFILL_PROMPT)
    results_3 = run_inference(llm, reqs_3, sampling_params)

    print("\nSaving results...")
    df_data = {
        pid_key: pid_values,
        "original_query": original_query_texts,
        "modified_query": modified_query_texts,
        "original_image_path": original_images,
        "modified_image_path": modified_images,
        "exp1_original_direct": results_1,
        "exp2_modified_direct": results_2,
        "exp3_mod_to_orig_prefill": results_3,
    }
    pd.DataFrame(df_data).to_json(output_path, orient="records",
                                  indent=2, force_ascii=False)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
