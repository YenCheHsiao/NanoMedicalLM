'''
Correct build_rotary_embeddings()
Instead of using 1/theta, use theta instead <- Original is correct
'''

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
from transformers import AutoTokenizer, get_scheduler
import time

import random
import numpy as np

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_rotary_embeddings(seq_len, head_dim, base=10000, *, device=None, dtype=None):
    # Use the model's device/dtype to avoid dtype mismatches
    pos = torch.arange(seq_len, device=device, dtype=dtype)
    idx = torch.arange(0, head_dim, 2, device=device)  # even dims
    freqs = 1.0 / (base ** (idx.to(dtype) / head_dim))  # <- original/correct
    angles = torch.outer(pos, freqs)                    # [seq_len, head_dim//2]
    return torch.cos(angles), torch.sin(angles)


def apply_rotary(x, cos, sin):
    # print(f"x.shape: {x.shape}")
    # print(f"cos.shape: {cos.shape}")
    # print(f"sin.shape: {sin.shape}")
    x1, x2 = x[..., ::2], x[..., 1::2] # even position, odd position of x
    x_rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return x_rot.flatten(-2)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.norm(dim=-1, keepdim=True)
        return self.weight * x / (norm / (x.size(-1) ** 0.5) + self.eps)

class GQAAttention(nn.Module):
    def __init__(self, embed_dim, q_heads, kv_heads, attn_dropout, proj_dropout):
        super().__init__()
        assert embed_dim % q_heads == 0
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = embed_dim // q_heads
        self.scale = self.head_dim ** 0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, self.head_dim * kv_heads)
        self.v_proj = nn.Linear(embed_dim, self.head_dim * kv_heads)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)
        
    def forward(self, x, cos, sin):
        B, T, _ = x.size()
        q = self.q_proj(x).view(B, T, self.q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        k = k.repeat_interleave(self.q_heads // self.kv_heads, dim=1)
        v = v.repeat_interleave(self.q_heads // self.kv_heads, dim=1)

        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        
        att = (q @ k.transpose(-2, -1)) / self.scale
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        att = att.masked_fill(mask, float('-inf'))
        weights = F.softmax(att, dim=-1)
        weights = self.attn_drop(weights)                # attention dropout
        
        out = weights @ v
        out = out.transpose(1, 2).reshape(B, T, -1)
        out = self.out_proj(out)
        out = self.proj_drop(out)                        # projection dropout
        return out

class FourLayerFFN(nn.Module):
    def __init__(self, dim, ffn_neurons, ffn_dropout):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(ffn_neurons)),
            nn.GELU(),
            nn.Dropout(ffn_dropout),   # dropout in the MLP
            nn.Linear(int(ffn_neurons), dim)
        )

    def forward(self, x):
        return self.ffn(x)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, 
                 q_heads, 
                 kv_heads, 
                 ffn_neurons, 
                 attn_dropout, 
                 ffn_dropout, 
                 resid_dropout,
                 proj_dropout):
        super().__init__()
        self.embed_dim = embed_dim
        self.q_heads = q_heads
        self.attn = GQAAttention(embed_dim, q_heads, kv_heads, 
                                 attn_dropout=attn_dropout,
                                 proj_dropout=proj_dropout)
        self.rms1 = RMSNorm(embed_dim)
        self.ffn = FourLayerFFN(embed_dim, ffn_neurons, ffn_dropout=ffn_dropout)
        self.rms2 = RMSNorm(embed_dim)
        
        self.resid_drop1 = nn.Dropout(resid_dropout)
        self.resid_drop2 = nn.Dropout(resid_dropout)
    
    def forward(self, x):
        seq_len = x.size(1)
        head_dim = self.embed_dim // self.q_heads
        cos, sin = build_rotary_embeddings(
            seq_len, head_dim, device=x.device, dtype=x.dtype
        )
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        x = x + self.resid_drop1(self.attn(x, cos, sin))
        x = self.rms1(x)
        x = x + self.resid_drop2(self.ffn(x))
        x = self.rms2(x)
        return x



class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_layers, q_heads, kv_heads, ffn_neurons,
                 attn_dropout, ffn_dropout, resid_dropout, emb_dropout, proj_dropout):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.emb_drop = nn.Dropout(emb_dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, q_heads, kv_heads, ffn_neurons,
                             attn_dropout=attn_dropout,
                             ffn_dropout=ffn_dropout,
                             resid_dropout=resid_dropout,
                             proj_dropout=proj_dropout) for _ in range(num_layers)
        ])
        # self.unembed = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, x):
        x = self.token_emb(x)
        x = self.emb_drop(x)           # embedding dropout
        for layer in self.layers:
            x = layer(x)
        # return self.unembed(x)
        # unembed via tied weights, no extra param registered
        return F.linear(x, self.token_emb.weight)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

from transformers import PreTrainedModel, PretrainedConfig
from torch import nn

# Your model definition (DecoderOnlyTransformer) should be imported or defined above

class CustomTransformerConfig(PretrainedConfig):
    model_type = "custom_transformer"

    def __init__(self, vocab_size=30522, 
                 embed_dim=512, 
                 num_layers=1, 
                 q_heads=8, 
                 kv_heads=4, 
                 ffn_neurons=1,
                 attn_dropout=0.0,
                 ffn_dropout=0.0,
                 resid_dropout=0.0,
                 emb_dropout=0.0, 
                 **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.ffn_neurons = ffn_neurons
        self.attn_dropout = attn_dropout
        self.ffn_dropout = ffn_dropout
        self.resid_dropout = resid_dropout
        self.emb_dropout = emb_dropout

from transformers.modeling_outputs import CausalLMOutput
from transformers.generation import GenerationMixin

class CustomTransformerForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = CustomTransformerConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = DecoderOnlyTransformer(
            vocab_size=config.vocab_size,
            embed_dim=config.embed_dim,
            num_layers=config.num_layers,
            q_heads=config.q_heads,
            kv_heads=config.kv_heads,
            # seq_len=config.seq_len,
            ffn_neurons=config.ffn_neurons,
            attn_dropout=config.attn_dropout,
            ffn_dropout=config.ffn_dropout,
            resid_dropout=config.resid_dropout,
            emb_dropout=config.emb_dropout,
            proj_dropout=config.proj_dropout
        )
        self.model.config = config  # for tokenizer/model.save_pretrained compatibility
        
        # Required by newer Transformers versions.
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict=True):
        logits = self.model(input_ids)
    
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            loss = loss.to(logits.dtype)

        if not return_dict:
            return (logits,) if loss is None else (loss, logits)
    
        return CausalLMOutput(
            loss=loss,
            logits=logits,
        )
    
    def set_input_embeddings(self, value):
        if value is not None and value.weight.shape == self.model.token_emb.weight.shape:
            self.model.token_emb = value
        else:
            print("⚠️ Skipped setting input embeddings due to shape mismatch or None.")

    def get_input_embeddings(self):
        return self.model.token_emb
    
    def get_output_embeddings(self):
        return None# self.model.unembed
    
    # def tie_weights(self):
    #     # Override to disable automatic weight tying
    #     pass
    
    def tie_weights(self, *args, **kwargs):
        # No separate output embedding exists because forward() directly uses
        # token_emb.weight through F.linear().
        return None

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        return {"input_ids": input_ids}

def str2dtype(s):
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[s]



def save_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = str2dtype(args.dtype)
    
    tokenizer = AutoTokenizer.from_pretrained("/home/ych22001/LLM/AI_Physician/Instruction_tuning_data/qa_jsonl_5w1h2ex_conv_noGoldinVal/Qwen3_bpe_tokenizer_4Kvocab_GK_5w1h2ex_conv_noGoldinVal_all_lowercase")
    
    config = CustomTransformerConfig(
        vocab_size=tokenizer.vocab_size,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        q_heads=args.q_heads,
        kv_heads=args.kv_heads,
        # seq_len=args.seq_len,
        ffn_neurons=args.ffn_neurons,
        attn_dropout=args.attn_dropout,
        ffn_dropout=args.ffn_dropout,
        resid_dropout=args.resid_dropout,
        emb_dropout=args.emb_dropout,
        proj_dropout=args.proj_dropout
    )
    
    model = CustomTransformerForCausalLM(config).to(device)
    # Move weights once; buffers and on-the-fly tensors will follow x.dtype/device
    model.to(device=device, dtype=compute_dtype)
    
    # dummy_input = torch.randint(0, config.vocab_size, (1, 128)).to(device)
    # outputs = model(input_ids=dummy_input)
    # Dummy run in the same dtype
    dummy_input = torch.randint(0, config.vocab_size, (1, 128), device=device)
    if device.type == "cuda" and compute_dtype in (torch.float16, torch.bfloat16):
        # optional autocast during forward for safety
        with torch.autocast(device_type="cuda", dtype=compute_dtype):
            outputs = model(input_ids=dummy_input)
    else:
        outputs = model(input_ids=dummy_input)

    print(outputs["logits"].shape)  # (1, 128, vocab_size)
    
    # Count parameters
    param_counts = count_parameters(model)
    print(param_counts, flush=True)
    
    model.save_pretrained(f"{args.save_name}")
    tokenizer.save_pretrained(f"{args.save_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save a decoder-only Transformer with GQA and RPE.")
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--q_heads", type=int, default=8)
    parser.add_argument("--kv_heads", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--ffn_neurons", type=int, default=1)
    parser.add_argument("--attn_dropout", type=float, default=0.0)
    parser.add_argument("--ffn_dropout", type=float, default=0.0)
    parser.add_argument("--resid_dropout", type=float, default=0.0)
    parser.add_argument("--emb_dropout", type=float, default=0.0)
    parser.add_argument("--proj_dropout", type=float, default=0.0)
    parser.add_argument("--save_name", default="model")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Compute dtype for model weights & on-the-fly tensors."
    )
    args = parser.parse_args()
    save_model(args)
