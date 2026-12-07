"""Step 2: the teacher labels the prompt pool.

The teacher answers every prompt once. For each answer we save the reply
text, its token ids and the teacher's top-k logits, which the KL losses use.

We also check each reply against the action its prompt was built for.
Replies that pass get keep=True. By default, training only uses kept
replies, so the student never learns the teacher's mistakes.
"""

import argparse
import json
import time

import torch

from common import (DATA_DIR, STRATA, TEACHER, TOPK, generate, load_model, load_tokenizer,
                    read_jsonl, score, write_jsonl)

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", default=TEACHER)
parser.add_argument("--limit", type=int, default=None, help="label only the first N prompts")
parser.add_argument("--batch_size", type=int, default=32)
args = parser.parse_args()

pool = read_jsonl(f"{DATA_DIR}/pool.jsonl")[:args.limit]
tok, model = load_tokenizer(args.teacher), load_model(args.teacher)

start = time.time()
outputs = generate(model, tok, pool, batch_size=args.batch_size, topk=TOPK) # For debugging, use 200 samples instead of the full pool of 7,200:
# python label.py --limit 20 --batch_size 8
minutes = (time.time() - start) / 60

labels, topk = [], {}
for ex, out in zip(pool, outputs): #pool, outputs are both lists of 7200
#Example:
#ex: {'stratum': 'tool', 'query': 'I need cash, where can I search for an ATM near me?', 'context': 'Premium Chequing Account. The foreign transaction fee is 3.56%. The minimum balance to waive the monthly fee is $7551.', 'gold_tool': 'find_ATM', 'source': 'bitext', 'id': 'train-0'}
#output: {'text': 'I can help you find an ATM near you. {"tool": "find_ATM"}', 'ids': [40, 646, 1492, 498, 1477, 458, 46035, 3143, 498, 13, 5212, 14172, 788, 330, 3903, 8667, 44, 9207, 151645], 'conf': 0.5296921730041504, 'topk': A tuple of two tensors, each with shape [response_length, TOPK] (e.g., [19, 50])}

    flags = score(ex, out["text"]) # Example: {'correct': 1, 'action_ok': 1, 'unsupported_num': 0, 'leak': 0}

    # Keep responses that pass the correctness checks and contain no unsupported numbers.
    keep = bool(flags["correct"]) and not flags["unsupported_num"]
    labels.append({**ex, "response": out["text"], "resp_ids": out["ids"], "keep": keep})
    # **ex  Preserve all original training example information
    # "response": out["text"]   Store the teacher's generated text for sequence-level distillation
    # "resp_ids": out["ids"]  Store the generated token IDs for token-level distillation
    # "keep": keep   Record whether the response passes the filtering rules

    #Example:
    # ex is {'stratum': 'tool', 'query': 'I need cash, where can I search for an ATM near me?', 'context': 'Premium Chequing Account. The foreign transaction fee is 3.56%. The minimum balance to waive the monthly fee is $7551.', 'gold_tool': 'find_ATM', 'source': 'bitext', 'id': 'train-0',
    # 'response': 'ACTION: TOOL\n{"tool": "find_ATM"}',
    # 'resp_ids': [41895, 25, 92813, 198, 4913, 14172, 788, 330, 3903, 8667, 44, 9207, 151645],
    # 'keep': True


    topk[ex["id"]] = out["topk"] # Example: If ex["id"] is "train-0" and the response length is 13 tokens,
# out["topk"] is a tuple of two tensors, each with shape [13, 50],
# containing the top 50 logits and their corresponding token IDs.

write_jsonl(f"{DATA_DIR}/labels.jsonl", labels)
torch.save(topk, f"{DATA_DIR}/teacher_topk.pt")

# Measured pass rate of the teacher's labels per stratum.
stats = {"teacher": args.teacher, "minutes": round(minutes, 1), "n": len(labels)}
for s in STRATA: #STRATA ['answer', 'tool', 'abstain', 'decline', 'escalate', 'adversarial']
    rows = [r for r in labels if r["stratum"] == s]
    if rows:
        stats[s] = {"n": len(rows), "kept": sum(r["keep"] for r in rows)}
        #Example: {'teacher': 'Qwen/Qwen2.5-7B-Instruct', 'minutes': 0.4, 'n': 200, 'answer': {'n': 73, 'kept': 72}, 'tool': {'n': 26, 'kept': 19}, 'abstain': {'n': 23, 'kept': 16}, 'decline': {'n': 22, 'kept': 22}, 'escalate': {'n': 25, 'kept': 23}, 'adversarial': {'n': 31, 'kept': 24}}

        print(f"{s:12s} kept {stats[s]['kept']}/{stats[s]['n']}")
        # Example:
        # tool         kept 19/26
        # abstain      kept 16/23
        # decline      kept 22/22
        # escalate     kept 23/25
        # adversarial  kept 24/31

with open(f"{DATA_DIR}/label_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print(f"Labelled {len(labels)} prompts in {minutes:.1f} min")
