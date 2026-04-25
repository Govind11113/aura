#!/usr/bin/env python3
"""
Aura-100M: RESUMABLE Version
=============================
Auto-detects checkpoints and resumes training.
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("=" * 60)
print("AURA-100M STARTING")
print("=" * 60)

print("[1/10] Loading Python libraries...")
try:
    import torch
    print(f"    torch {torch.__version__} OK")
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, get_cosine_schedule_with_warmup
    print("    transformers OK")
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    print("    tokenizers OK")
    from datasets import load_dataset
    print("    datasets OK")
    from tqdm import tqdm
    print("    tqdm OK")
    from pathlib import Path
    print("    pathlib OK")
except Exception as e:
    print(f"[ERROR] Missing library: {e}")
    print("Run: pip3 install torch transformers datasets tokenizers tqdm")
    exit(1)

print("[2/10] Checking GPU...")
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("    Apple GPU (10-core) READY")
else:
    device = torch.device("cpu")
    print("    CPU mode (slower but works)")

# Config
OUTPUT_DIR = "./aura-100m-output"
CACHE_DIR = "./aura_data_cache"
SEQ_LEN = 512
BATCH_SIZE = 4
MAX_STEPS = 10000
LR = 6e-4
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# CHECK FOR EXISTING CHECKPOINTS
print("[3/10] Looking for checkpoints...")
start_step = 0
checkpoint_path = None

# Find highest checkpoint
for step in range(MAX_STEPS, 0, -1):
    cp = Path(OUTPUT_DIR) / f"ckpt-{step}"
    if cp.exists() and (cp / "pytorch_model.bin").exists() or (cp / "model.safetensors").exists():
        checkpoint_path = str(cp)
        start_step = step
        print(f"    FOUND checkpoint at step {step}!")
        print(f"    Will resume training from step {step}")
        break

if checkpoint_path is None:
    print("    No checkpoint found. Starting from scratch.")

print("[4/10] Loading tokenizer...")
tok_path = Path(OUTPUT_DIR) / "tokenizer.json"
if tok_path.exists():
    print("    Found existing tokenizer!")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_file(str(tok_path)),
        bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>"
    )
else:
    print("    Training new tokenizer (one-time, ~3 min)...")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Whitespace(),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=48000, special_tokens=["<pad>", "<unk>", "<s>", "</s>"], show_progress=True)

    def text_stream():
        count = 0
        try:
            ds = load_dataset("wikimedia/wikipedia", "20231101.hi", split="train", streaming=True, cache_dir=CACHE_DIR)
            for item in ds:
                yield item["text"]
                count += 1
                if count >= 100000: break
        except Exception as e:
            print(f"    Warning: {e}")
        try:
            ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True, cache_dir=CACHE_DIR)
            for item in ds:
                yield item["text"]
                count += 1
                if count >= 200000: break
        except Exception as e:
            print(f"    Warning: {e}")

    tok.train_from_iterator(text_stream(), trainer=trainer)
    tok.save(str(tok_path))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>")
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"    Tokenizer saved! Vocab size: {tok.get_vocab_size()}")

print("[5/10] Creating/Loading model...")

if checkpoint_path:
    print(f"    Loading model from {checkpoint_path}...")
    model = LlamaForCausalLM.from_pretrained(checkpoint_path).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"    Model loaded: {total/1e6:.1f}M parameters on {device}")
else:
    print("    Creating new model (~100M params)...")
    cfg = LlamaConfig(
        vocab_size=48000, hidden_size=768, intermediate_size=2048,
        num_hidden_layers=10, num_attention_heads=12, num_key_value_heads=4,
        max_position_embeddings=512, rms_norm_eps=1e-6, rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=2, eos_token_id=3, pad_token_id=0,
    )
    model = LlamaForCausalLM(cfg).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"    Model ready: {total/1e6:.1f}M parameters on {device}")

print("[6/10] Loading training data (Hindi + English only)...")
print("    This takes 3-5 minutes on first run. Please wait...")

datasets_list = []
weights = []

try:
    print("    -> Loading Hindi Wikipedia...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.hi", split="train", streaming=True, cache_dir=CACHE_DIR)
    ds = ds.map(lambda x: {"text": x["text"]}, remove_columns=ds.column_names)
    datasets_list.append(ds)
    weights.append(0.5)
    print("       OK")
except Exception as e:
    print(f"       FAILED: {e}")

try:
    print("    -> Loading English Wikipedia...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True, cache_dir=CACHE_DIR)
    ds = ds.map(lambda x: {"text": x["text"]}, remove_columns=ds.column_names)
    datasets_list.append(ds)
    weights.append(0.5)
    print("       OK")
except Exception as e:
    print(f"       FAILED: {e}")

if not datasets_list:
    print("[ERROR] Could not load any datasets!")
    exit(1)

tw = sum(weights)
weights = [w / tw for w in weights]
from datasets import interleave_datasets
mixed = interleave_datasets(datasets_list, probabilities=weights, seed=42)
print("    Data mixed successfully!")

print("[7/10] Preparing data loader...")
class SimpleDataset(torch.utils.data.IterableDataset):
    def __init__(self, source, tok, seq):
        self.source, self.tok, self.seq, self.buf = source, tok, seq, []
    def __iter__(self):
        for item in self.source:
            txt = item.get("text", "")
            if not txt or len(txt) < 20: continue
            toks = self.tok.encode(txt, add_special_tokens=False)
            self.buf.extend(toks)
            while len(self.buf) >= self.seq + 1:
                chunk = self.buf[:self.seq + 1]
                self.buf = self.buf[self.seq:]
                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long)
                }

loader = torch.utils.data.DataLoader(
    SimpleDataset(mixed, tokenizer, SEQ_LEN),
    batch_size=BATCH_SIZE,
    num_workers=0,
    pin_memory=False,
)
print("    DataLoader ready!")

print("[8/10] Setting up optimizer...")
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
scheduler = get_cosine_schedule_with_warmup(
    optimizer, 
    num_warmup_steps=500, 
    num_training_steps=MAX_STEPS,
    last_epoch=start_step - 1 if start_step > 0 else -1  # Resume scheduler
)
micro_steps = max(1, 32 // BATCH_SIZE)
tokens_per_step = 32 * SEQ_LEN
print(f"    Gradient accumulation: {micro_steps} steps")
print(f"    Resuming from step: {start_step}")

print("[9/10] Starting training loop...")
print("=" * 60)
print("TRAINING IS LIVE!")
print("=" * 60)
print(f"Progress: {start_step}/{MAX_STEPS} steps")
print("If you want to stop, press Ctrl+C")
print("You can resume anytime by running this script again")
print("=" * 60)

model.train()
optimizer.zero_grad()

step = start_step
batch_count = 0
pbar = tqdm(total=MAX_STEPS, initial=start_step, desc="Training Aura-100M")
import time
start_time = time.time()

# Skip batches if resuming (approximate)
if start_step > 0:
    print(f"    Skipping ~{start_step * micro_steps} batches to reach step {start_step}...")
    skip_count = 0
    target_skip = start_step * micro_steps
    for batch in loader:
        skip_count += 1
        if skip_count >= target_skip:
            break
    print(f"    Skipped {skip_count} batches. Training resumes now.")

for batch in loader:
    ids = batch["input_ids"].to(device)
    lbl = batch["labels"].to(device)

    out = model(input_ids=ids, labels=lbl)
    loss = out.loss / micro_steps
    loss.backward()

    batch_count += 1

    if batch_count % micro_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if step % 25 == 0:
            lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - start_time
            tok_sec = (step * tokens_per_step) / elapsed if elapsed > 0 else 0
            pbar.set_postfix({
                "loss": f"{loss.item()*micro_steps:.4f}",
                "lr": f"{lr:.2e}",
                "tok/s": f"{tok_sec:.0f}",
            })

        if step > 0 and step % 2000 == 0:
            sp = Path(OUTPUT_DIR) / f"ckpt-{step}"
            sp.mkdir(exist_ok=True)
            model.save_pretrained(sp)
            tokenizer.save_pretrained(sp)
            print(f"\n[CHECKPOINT] Saved at step {step}: {sp}\n")

        step += 1
        pbar.update(1)

        if step >= MAX_STEPS:
            break

elapsed = time.time() - start_time
final = Path(OUTPUT_DIR) / "aura-100m-final"
final.mkdir(exist_ok=True)
model.save_pretrained(final)
tokenizer.save_pretrained(final)

print("=" * 60)
print("TRAINING COMPLETE!")
print(f"Model saved: {final}")
print(f"Total time: {int(elapsed//3600)}h {int((elapsed%3600)//60)}m {int(elapsed%60)}s")
print("=" * 60)

# GENERATION MODE
def generate(model_path, prompt, max_new=150):
    from transformers import pipeline
    gen = pipeline("text-generation", model=model_path, tokenizer=model_path, device_map="mps", torch_dtype=torch.float32)
    out = gen(prompt, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_p=0.95, return_full_text=False)
    return out[0]["generated_text"]

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "generate"], default="train")
    p.add_argument("--model-path", default="./aura-100m-output/aura-100m-final")
    p.add_argument("--prompt", default="भारत की राजधानी क्या है")
    args = p.parse_args()

    if args.mode == "generate":
        print(generate(args.model_path, args.prompt))