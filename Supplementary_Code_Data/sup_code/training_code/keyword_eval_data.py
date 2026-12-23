import os
from datasets import load_dataset, load_from_disk


def load_keyword_eval_dataset(data_path: str):
    """
    Load a separate GoldStandard keyword-eval dataset while preserving columns
    such as question, answer, and keywords.

    Supported inputs:
      - .json / .jsonl
      - .csv
      - Hugging Face dataset saved with save_to_disk/load_from_disk
      - dataset script/name accepted by datasets.load_dataset
    """
    if data_path is None:
        return None

    if os.path.isdir(data_path):
        try:
            ds = load_from_disk(data_path)
            if hasattr(ds, "keys"):
                split_name = list(ds.keys())[0]
                print(f"[KeywordEval Data] Using split: {split_name}", flush=True)
                return ds[split_name]
            return ds
        except Exception:
            ds = load_dataset(data_path)
            if hasattr(ds, "keys"):
                split_name = list(ds.keys())[0]
                print(f"[KeywordEval Data] Using split: {split_name}", flush=True)
                return ds[split_name]
            return ds

    if data_path.endswith((".json", ".jsonl")):
        return load_dataset("json", data_files=data_path)["train"]

    if data_path.endswith(".csv"):
        return load_dataset("csv", data_files=data_path)["train"]

    raise ValueError(
        f"Unsupported --keyword_eval_file: {data_path}. "
        "Use .json, .jsonl, .csv, or a dataset saved with load_from_disk."
    )
