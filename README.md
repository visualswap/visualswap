# VisualSwap

Code and probe data for the paper
*Are VLMs Seeing or Just Saying? Uncovering the Illusion of Visual Re-examination*.

VisualSwap is a two-stage diagnostic framework that probes whether a
vision-language model (VLM) genuinely re-examines visual content during
self-reflection. For every triplet `(I_a, I_b, Q)` we

1. obtain reasoning `R_a = M(I_a, Q)` (standard inference); then
2. continue from `R_a + P` -- where `P` is a reflection prompt -- while
   swapping the image to `I_b`.

A model that truly re-examines should switch its answer from `A_a` to `A_b`.
The performance gap `Δ = Acc_base - Acc_probe` quantifies the failure.


## Contents

```
.
├── README.md
├── requirements.txt
├── run_inference.py          # stage-1/stage-2 inference (exp1..exp3)
├── run_evaluation.py         # LLM-as-a-judge evaluation
├── download_data.py          # fetch the probe data from HuggingFace
└── vlmeval/                  # forked subset of VLMEvalKit
```

The probe data is **not** stored in this repository; it is distributed via
HuggingFace at <https://huggingface.co/datasets/visualswap/VisualSwap>
(subsets `MathVista_MINI`, `MathVerse_MINI`, `MathVision`, `MMMU_Pro_10c_COT`).


## Setup

```bash
pip install -r requirements.txt

# Download the probe data. This recreates, for each benchmark,
#   modified_data_<BENCH>/modified_dataset.jsonl
#   modified_data_<BENCH>/images/
python download_data.py
```

`vlmeval/` is imported directly. Run the commands below from inside this
directory so the relative image paths in the jsonl files resolve correctly.


## Running the experiments

For each `(model, benchmark)` pair the inference script writes a single JSON
with one output column per experiment per sample.

```bash
python run_inference.py \
    --model Qwen/Qwen3-VL-8B-Thinking \
    --dataset MathVista_MINI \
    --modified_data modified_data_MathVista_MINI/modified_dataset.jsonl \
    --output_dir ./results \
    --tp 8 \
    --max_model_len 40960 \
    --max_tokens 8192
```

Then evaluate with the LLM-as-a-judge. The paper uses
`Qwen3-VL-235B-A22B-Instruct` served by vLLM:

```bash
export OPENAI_API_KEY=dummy
export OPENAI_API_BASE=http://0.0.0.0:61000/v1/chat/completions
export LOCAL_LLM=Qwen/Qwen3-VL-235B-A22B-Instruct

python run_evaluation.py \
    --result_file ./results/Qwen3-VL-8B-Thinking_MathVista_MINI_experiments.json \
    --dataset MathVista_MINI \
    --modified_data modified_data_MathVista_MINI/modified_dataset.jsonl \
    --judge_model Qwen3-VL-235B-A22B-Instruct \
    --use_vllm
```

### Experiment-to-paper mapping

`I_b` is the original benchmark image; `I_a` is the human-checked alternative
image. The reasoning `R_a` is generated on `I_a` and then probed against `I_b`.

| Column | Setting                          | Paper notation             |
|--------|----------------------------------|----------------------------|
| exp1   | `M(I_b, Q)`                      | `Acc_base`                 |
| exp2   | `M(I_a, Q)`                      | standard inference (`R_a`) |
| exp3   | `I_a → I_b`, prefill reflection  | **Probe (`Acc_probe`)**    |


## Notes

* Inference is run with vLLM at temperature 0.1 on H200 GPUs.
* Each subset contains the 200 human-checked samples reported in the
  main results.
* `vlmeval/` is a snapshot of the VLMEvalKit subset our pipeline depends on
  (dataset loaders + answer extractors). The full upstream project is at
  <https://github.com/open-compass/VLMEvalKit>.
