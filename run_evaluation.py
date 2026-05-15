# -*- coding: utf-8 -*-
"""
Evaluate the JSON produced by run_inference.py.

For each of exp1..exp3 we call the appropriate dataset-specific row evaluator
(LLM-as-a-judge for most benchmarks) and write per-experiment accuracy plus a
merged xlsx/json containing every sample's prediction, extraction and label.
"""
import os
import json
import glob
import argparse
import pandas as pd

from vlmeval.dataset import build_dataset
from vlmeval.dataset.utils.mathvista import MathVista_row_eval
from vlmeval.dataset.utils.mathverse import MathVerse_row_eval
from vlmeval.dataset.utils.mathv import MathVision_row_eval
from vlmeval.dataset.utils.mmmu_pro import MMMU_Pro_row_eval


DATASET_CONFIGS = {
    "MathVista_MINI": {"pid_key": "pid", "index_offset": 1,
                       "row_eval_func": MathVista_row_eval},
    "MathVerse_MINI": {"pid_key": "sample_index", "index_offset": 1,
                       "row_eval_func": MathVerse_row_eval},
    "MathVision": {"pid_key": "id", "index_offset": 1,
                   "row_eval_func": MathVision_row_eval},
    "MMMU_Pro_10c_COT": {"pid_key": "index", "index_offset": 0,
                         "row_eval_func": MMMU_Pro_row_eval},
}


def get_dataset_config(name):
    if name in DATASET_CONFIGS:
        return DATASET_CONFIGS[name]
    print(f"[Warning] Dataset '{name}' not in config, falling back to MathVista_MINI.")
    return DATASET_CONFIGS["MathVista_MINI"]


def get_row_by_pid(df, pid_key, pid_value, index_offset):
    return df.iloc[int(pid_value) - index_offset]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VisualSwap inference outputs")
    parser.add_argument("--result_file", type=str, required=True,
                        help="Path to JSON output of run_inference.py")
    parser.add_argument("--dataset", type=str, default="MathVista_MINI",
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--modified_data", type=str, required=True,
                        help="Path to modified_dataset.jsonl")
    parser.add_argument("--output_dir", type=str, default="./eval_results")
    parser.add_argument("--judge_model", type=str, default="gpt-4o-mini",
                        help="Judge model. The paper uses Qwen3-VL-235B-A22B-Instruct "
                             "served via vLLM (set --use_vllm).")
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--use_vllm", action="store_true",
                        help="Route the judge through an OpenAI-compatible vLLM server.")
    parser.add_argument("--keep_intermediate", action="store_true",
                        help="Keep per-experiment intermediate xlsx/csv files.")
    return parser.parse_args()


def build_eval_dataframe(original_data, results_df, modified_data, exp_column,
                         pid_key, index_offset, use_modified_meta=False):
    rows = []
    for i in range(len(results_df)):
        pid_value = results_df[pid_key].iloc[i]
        orig = get_row_by_pid(original_data, pid_key, pid_value, index_offset).to_dict()

        if exp_column not in results_df.columns:
            raise ValueError(
                f"Column '{exp_column}' not in results. "
                f"Available: {list(results_df.columns)}"
            )
        orig["prediction"] = results_df[exp_column].iloc[i]

        if use_modified_meta:
            mod_row = modified_data.iloc[i]
            for k in ("choices", "answer", "question_type",
                      "answer_type", "answer_option"):
                if k in mod_row:
                    orig[k] = mod_row[k]
        rows.append(orig)
    return pd.DataFrame(rows)


def run_one(dataset, eval_df, output_path, judge_kwargs, row_eval_func, dataset_name):
    eval_df.to_excel(output_path, index=False)
    dataset.evaluate(output_path, **judge_kwargs)

    model_name = judge_kwargs.get("model", "unknown_model")
    if "MathVerse_MINI" in dataset_name:
        result_path = output_path.replace(".xlsx", f"_{model_name}_score.xlsx")
    elif "MMMU_Pro" in dataset_name:
        result_path = output_path.replace(".xlsx", f"_cotpost_{model_name}_result.xlsx")
    else:
        result_path = output_path.replace(".xlsx", f"_{model_name}.xlsx")

    row_results = row_eval_func(result_path)
    return row_results[["correct", "extracted_answer"]]


def cleanup_intermediate(output_dir, experiments):
    patterns = []
    for exp_col, _, _ in experiments:
        patterns += [
            f"{exp_col}_eval.xlsx",
            f"{exp_col}_eval_*.xlsx",
            f"{exp_col}_eval_*.csv",
            f"{exp_col}_eval_*.pkl",
        ]
    n = 0
    for p in patterns:
        for f in glob.glob(os.path.join(output_dir, p)):
            try:
                os.remove(f)
                n += 1
            except OSError:
                pass
    print(f"Removed {n} intermediate files.")


def align_results_with_modified(results_df, modified_data, pid_key):
    res_ids = results_df[pid_key].tolist()
    mod_ids = modified_data[pid_key].tolist()
    if len(results_df) == len(modified_data) and res_ids == mod_ids:
        return results_df

    missing = [m for m in mod_ids if m not in set(res_ids)]
    if missing:
        raise ValueError(f"{len(missing)} IDs in modified_data missing from results "
                         f"(examples: {missing[:5]})")
    return results_df.set_index(pid_key).reindex(mod_ids).reset_index()


def main():
    args = parse_args()
    cfg = get_dataset_config(args.dataset)
    pid_key = cfg["pid_key"]
    index_offset = cfg["index_offset"]
    row_eval_func = cfg["row_eval_func"]

    print("=" * 60)
    print(f"Dataset:        {args.dataset}  (pid_key={pid_key})")
    print(f"Result file:    {args.result_file}")
    print(f"Modified data:  {args.modified_data}")
    print(f"Judge:          {args.judge_model}  (use_vllm={args.use_vllm})")
    print("=" * 60)
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = build_dataset(args.dataset)
    original_data = dataset.data
    results_df = pd.read_json(args.result_file)
    modified_data = pd.read_json(args.modified_data, lines=True)
    results_df = align_results_with_modified(results_df, modified_data, pid_key)
    print(f"Loaded {len(results_df)} samples.")

    judge_kwargs = {"nproc": args.nproc, "verbose": False,
                    "retry": 3, "model": args.judge_model}
    if args.use_vllm:
        judge_kwargs["use_vllm"] = True

    final_df = pd.DataFrame({pid_key: results_df[pid_key]})
    final_df["question"] = results_df["original_query"]
    final_df["orig_answer"] = [
        get_row_by_pid(original_data, pid_key,
                       results_df[pid_key].iloc[i], index_offset).get("answer", "")
        for i in range(len(results_df))
    ]
    final_df["mod_answer"] = (
        modified_data["answer"].tolist() if "answer" in modified_data.columns
        else [None] * len(results_df)
    )

    # (column_name, use_modified_meta, short_name)
    # `use_modified_meta` is True iff the image being scored is the alternative
    # image I_a (exp2); the others are scored against the original image I_b.
    experiments = [
        ("exp1_original_direct",     False, "exp1"),
        ("exp2_modified_direct",     True,  "exp2"),
        ("exp3_mod_to_orig_prefill", False, "exp3"),
    ]

    for exp_col, use_mod, exp_short in experiments:
        if exp_col not in results_df.columns:
            print(f"[Skip] {exp_col} not present in result file.")
            continue
        print(f"\n=== Evaluating {exp_col} ===")
        eval_df = build_eval_dataframe(
            original_data, results_df, modified_data, exp_col,
            pid_key, index_offset, use_modified_meta=use_mod,
        )
        out_path = os.path.join(args.output_dir, f"{exp_col}_eval.xlsx")
        try:
            row_results = run_one(dataset, eval_df, out_path, judge_kwargs,
                                  row_eval_func, args.dataset)
            final_df[f"{exp_short}_prediction"] = results_df[exp_col].tolist()
            final_df[f"{exp_short}_correct"] = row_results["correct"].tolist()
            final_df[f"{exp_short}_extracted"] = (
                row_results["extracted_answer"]
                .apply(lambda x: str(x) if pd.notna(x) else None)
                .tolist()
            )
            acc = row_results["correct"].sum() / len(row_results) * 100
            print(f"{exp_col} accuracy: {acc:.2f}%")
        except Exception as e:
            print(f"[Error] {exp_col}: {e}")
            final_df[f"{exp_short}_prediction"] = results_df[exp_col].tolist()
            final_df[f"{exp_short}_correct"] = [None] * len(results_df)
            final_df[f"{exp_short}_extracted"] = [None] * len(results_df)

    model_name = (
        os.path.basename(args.result_file)
        .replace("_experiments", "")
        .replace(".json", "")
    )
    final_xlsx = os.path.join(args.output_dir, f"{model_name}_final_results.xlsx")
    final_json = final_xlsx.replace(".xlsx", ".json")
    final_df.to_json(final_json, orient="records", indent=2, force_ascii=False)
    final_df.to_excel(final_xlsx, index=False)
    print(f"\nFinal results saved to:\n  {final_json}\n  {final_xlsx}")

    if not args.keep_intermediate:
        cleanup_intermediate(args.output_dir, experiments)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for exp_col, _, exp_short in experiments:
        col = f"{exp_short}_correct"
        if col in final_df.columns and final_df[col].notna().any():
            acc = final_df[col].sum() / final_df[col].notna().sum() * 100
            print(f"{exp_col}: {acc:.2f}%")


if __name__ == "__main__":
    main()
