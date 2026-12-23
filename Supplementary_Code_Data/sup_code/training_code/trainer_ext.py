from transformers import Trainer
from torch.utils.data import DataLoader
import torch
import torch.distributed as dist

class TokenCountingTrainer(Trainer):
    def __init__(self, *args, shuffle_train: bool = True, start_tokens_seen: int = 0, no_train_accuracy: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokens_seen = int(start_tokens_seen)
        self.shuffle_train = bool(shuffle_train)
        self.no_train_accuracy = bool(no_train_accuracy)
        self._acc_correct = 0
        self._acc_total = 0

    def training_step(self, model, inputs, *args, **kwargs):
        labels = inputs.get("labels", None)
        if labels is not None:
            with torch.no_grad():
                self.tokens_seen += int((labels != -100).sum().item())
        return super().training_step(model, inputs, *args, **kwargs)

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        return DataLoader(
            self.train_dataset,
            batch_size=self._train_batch_size,
            shuffle=self.shuffle_train,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Let the model compute the standard loss (your model already shifts internally)
        outputs = model(**inputs)
        loss = outputs.loss
    
        # --- Training accuracy (token-level) on the SAME batch ---
        # Only do this during training (not eval)
        if model.training and (not self.no_train_accuracy):
            labels = inputs.get("labels", None)
            logits = getattr(outputs, "logits", None)
    
            if labels is not None and logits is not None:
                # logits: [B, T, V], labels: [B, T]
                # Compare pred[t] with label[t+1] (same alignment as loss)
                preds = torch.argmax(logits[:, :-1, :], dim=-1)   # [B, T-1]
                lab   = labels[:, 1:]                             # [B, T-1]
    
                mask = (lab != -100)
                total = mask.sum()
    
                if total.item() > 0:
                    correct = (preds[mask] == lab[mask]).sum()
    
                    # Reduce across ranks if distributed
                    if dist.is_available() and dist.is_initialized():
                        tmp = torch.stack([correct, total]).to(torch.long)
                        dist.all_reduce(tmp, op=dist.ReduceOp.SUM)
                        correct = tmp[0]
                        total = tmp[1]
    
                    # Accumulate as Python ints (cheap, no GPU memory growth)
                    self._acc_correct += int(correct.detach().cpu().item())
                    self._acc_total   += int(total.detach().cpu().item())
    
        return (loss, outputs) if return_outputs else loss
    
    def log(self, logs, *args, **kwargs):
        # Inject training accuracy when Trainer logs training loss
        logs = dict(logs)  # avoid mutating upstream dict
    
        if (not self.no_train_accuracy) and self._acc_total > 0:
            logs["train_accuracy"] = float(self._acc_correct / self._acc_total)
            logs["train_n_tokens"] = int(self._acc_total)
    
            # reset after logging so it matches the same window as train_loss
            self._acc_correct = 0
            self._acc_total = 0
        elif not self.no_train_accuracy:
            logs["train_n_tokens"] = 0
    
        return super().log(logs, *args, **kwargs)