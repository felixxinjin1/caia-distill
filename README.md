# Distilling Caia

This project explores how to distil a large banking assistant into smaller language models while preserving response quality and reliability. It compares response distillation (CE), forward KL and reverse KL using LoRA fine-tuning, and evaluates accuracy, GPU memory, throughput and latency.

## 1. Installation

From the project directory, using Python 3.11 and an NVIDIA GPU with CUDA support:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Data and models

The scripts download the public datasets and pretrained models from Hugging Face on first use. No manual downloads are needed.

**Data:** `legacy-datasets/banking77` and `bitext/Bitext-retail-banking-llm-chatbot-training-dataset`, combined with a fictional banking knowledge base and handwritten prompts. The scripts generate 7,200 training prompts and 1,300 test questions across six banking behaviour categories. Of the 7,200 teacher responses, 6,857 pass the filtering checks.

**Teacher:** `Qwen/Qwen2.5-7B-Instruct`

**Students:**
- `Qwen/Qwen2.5-0.5B-Instruct`
- `Qwen/Qwen2.5-1.5B-Instruct`
- `HuggingFaceTB/SmolLM2-360M-Instruct`
- `HuggingFaceTB/SmolLM2-1.7B-Instruct`

## 3. Training and evaluation

Run the complete study (15 training runs and 20 model evaluations):

```bash
bash run_all.sh
```

To reproduce just the recommended Qwen2.5-0.5B student and the teacher baseline instead, run:

```bash
python data.py
python label.py
python evaluate.py --model Qwen/Qwen2.5-7B-Instruct --name teacher
python train.py --student Qwen/Qwen2.5-0.5B-Instruct --name qwen0.5_strat_ce_s0 --mix stratified --loss ce --seed 0
python evaluate.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter runs/qwen0.5_strat_ce_s0 --name qwen0.5_strat_ce_s0
python report.py
```

The default training settings are approximately 4,000 examples (4,002 for the stratified mix), 2 epochs, batch size 8 and learning rate 0.0002. Adapters are saved in `runs/`, evaluation results in `results/`, and summary tables in `results/report.md`.

The full script skips completed steps. For a fresh experiment, use a clean project copy without previously generated `data/`, `runs/` or `results/` directories.

## 4. Random seeds

Dataset construction uses seed 0, and the two knowledge bases use seeds 1 and 2. Training uses seed 0 except for the Qwen2.5-1.5B CE comparison of natural and stratified data mixes, which uses seeds 0, 1 and 2. All models use the same test set and greedy decoding.

## 5. Results

The following results use filtered, stratified training data and CE loss with seed 0 for all four students. Macro accuracy is the average accuracy across the six behaviour categories.

| Model | Macro accuracy | Worst category | Peak VRAM (GB) | Tokens/s | Training time | Gates |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-7B (teacher) | 89.9% | 78.3% | 19.32 | 241 | N/A | Reference |
| SmolLM2-360M | 94.1% | 78.3% | 2.88 | 1,214 | 3.6 min | Fail |
| **Qwen2.5-0.5B** | **95.7%** | **85.0%** | **2.46** | **1,267** | **3.5 min** | **Pass** |
| Qwen2.5-1.5B | 96.0% | 85.0% | 6.04 | 714 | 9.3 min | Pass |
| SmolLM2-1.7B | 95.6% | 86.7% | 12.57 | 548 | 10.8 min | Pass |

Qwen2.5-0.5B is the recommended student because it passes all teacher-relative gates with the lowest GPU memory usage. The stratified mix improves reliability across seeds, and adding KL loss shows no clear advantage over CE. Full results are in `results/report.md`.

These are proof of concept results, not evidence of production readiness. The policy prompt was revised after inspecting initial teacher errors, including test errors.

## 6. Hardware and runtime

All experiments ran on one NVIDIA GeForce RTX 4090 (24 GB VRAM) using BF16. Inference throughput was measured with batch size 32. Teacher labelling took 8.2 minutes, and the 15 training runs took about 110 minutes in total. Allow around 2 hours for labelling and training, plus time for model downloads and evaluation.
