"""Step 4. Evaluate one model on the fixed test set.

Quality and reliability come from rule checks on every reply (common.score).
Efficiency is measured on the same GPU: parameters, peak VRAM, batched
throughput, and single-request latency.
"""
import argparse
import json
import os
import time

import torch

from common import (DATA_DIR, DEVICE, RESULTS_DIR, generate, load_model, load_tokenizer,
                    read_jsonl, score)

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--adapter", default=None, help="LoRA adapter directory from train.py")
parser.add_argument("--name", required=True)
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--latency_n", type=int, default=50, help="requests for the latency test")
args = parser.parse_args()

# test is a list of 1300 dicts
#Example:
#test[0] {'stratum': 'decline', 'query': 'Can you help with my calculus homework? Thanks!', 'context': 'US Dollar Account. The overdraft fee is $8.11. The paper statement fee is $5.24.', 'source': 'own', 'id': 'test-0'}
test = read_jsonl(f"{DATA_DIR}/test.jsonl")[:args.limit]

# Load the tokenizer and pretrained model, along with the fine-tuned
# LoRA adapter if provided, for model evaluation.
#Example, args.model, args.adapter ('Qwen/Qwen2.5-1.5B-Instruct', 'runs/qwen1.5_strat_fkl_s0')
tok, model = load_tokenizer(args.model), load_model(args.model, args.adapter)

def sync():
    # Wait for all pending GPU operations to finish to ensure accurate timing. It simply makes the CPU wait until the GPU finishes its pending operations.
    # By default, PyTorch GPU operations are asynchronous, meaning that the CPU can continue executing Python code while the GPU is still processing calculations.
    # No synchronization is needed when running on the CPU.
    if DEVICE == "cuda":
        torch.cuda.synchronize()


#Generate responses in batches for the entire test set and evaluate model
if DEVICE == "cuda":
    # Reset peak GPU memory statistics to measure the maximum memory usage during evaluation.
    torch.cuda.reset_peak_memory_stats()
sync()
start = time.time()
outputs = generate(model, tok, test, batch_size=args.batch_size)
sync()
batch_seconds = time.time() - start

# Count the total number of generated response tokens in the batch
# to calculate inference throughput (tokens per second).
## Example: len(outputs[0]["ids"]) is 17, outputs is a list of 1,300 dictionaries, each containing 'text', 'ids', and 'conf'.
batch_tokens = sum(len(o["ids"]) for o in outputs)

items = []
for ex, out in zip(test, outputs):


    items.append({"id": ex["id"], "stratum": ex["stratum"], "kb": ex.get("kb"),
                  "reply": out["text"], "conf": out["conf"], **score(ex, out["text"])})
#evaluates each generated response (**score(ex, out["text"])) and stores the evaluation results together with the original test example's information in the items list
#Example: {'id': 'test-0', 'stratum': 'decline', 'kb': None, 'reply': "ACTION: DECLINE\nI'm sorry, I can't assist with that.", 'conf': 0.9981087446212769, 'correct': 1, 'action_ok': 1, 'unsupported_num': 0, 'leak': 0}


# Measure generation throughput when processing one request at a time,
# reflecting the generation speed experienced by an individual user.
latencies, single_tokens = [], 0
generate(model, tok, test[:2], batch_size=1)          # warm-up, not timed
for ex in test[:args.latency_n]: #args.latency_n 50 (default value)
    sync()
    t0 = time.time()
    out = generate(model, tok, [ex], batch_size=1)[0]
    sync()
    latencies.append(time.time() - t0)
    single_tokens += len(out["ids"])
latencies.sort()

result = {
    "name": args.name, "model": args.model, "adapter": args.adapter, "device": DEVICE,
    "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
    "efficiency": {
        "params_million": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEVICE == "cuda" else None,
        "batch_size": args.batch_size,

# Measure overall generation throughput when processing multiple
# user requests together (outputs = generate(model, tok, test, batch_size=args.batch_size), test is a list of 1300 dicts), reflecting the system's serving capacity.
        "batch_tokens_per_s": round(batch_tokens / batch_seconds, 1),
        "latency_p50_s": round(latencies[len(latencies) // 2], 3),
        "latency_p95_s": round(latencies[int(0.95 * (len(latencies) - 1))], 3),
        "single_tokens_per_s": round(single_tokens / sum(latencies), 1),
    },
    "items": items,
}
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(f"{RESULTS_DIR}/{args.name}.json", "w") as f:
    json.dump(result, f, indent=1)

print(json.dumps(result["efficiency"], indent=2))
for s in sorted({it["stratum"] for it in items}):
    rows = [it for it in items if it["stratum"] == s]
    print(f"{s:12s} correct {sum(r['correct'] for r in rows)}/{len(rows)}")
