from typing import List, Dict, Any
import torch


class DynamicBatchCollator:
    """
    Pads each batch to the max length INSIDE that batch (dynamic).
    - input_ids padded with pad_id
    - labels padded with -100
    - attention_mask padded with 0
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.pad_id = int(self.tokenizer.pad_token_id)

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = 0
        for f in features:
            max_len = max(max_len, len(f["input_ids"]))

        input_ids, labels, attention_mask = [], [], []
        for f in features:
            ids = list(f["input_ids"])
            lab = list(f["labels"])
            att = list(f.get("attention_mask", [1] * len(ids)))

            pad_n = max_len - len(ids)
            if pad_n > 0:
                ids = ids + [self.pad_id] * pad_n
                lab = lab + [-100] * pad_n
                att = att + [0] * pad_n

            input_ids.append(ids)
            labels.append(lab)
            attention_mask.append(att)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }