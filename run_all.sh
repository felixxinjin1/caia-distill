#!/bin/bash
# Full study on one 24 GB GPU. Each line can also be run on its own.
#
# Resumable: a step is skipped when its output file already exists, so after a crash
# just run this script again. After changing data.py, common.py (prompt, TOOLS) or the
# teacher, delete data/, runs/ and results/ first, otherwise old outputs are reused.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation

Q15=Qwen/Qwen2.5-1.5B-Instruct
Q05=Qwen/Qwen2.5-0.5B-Instruct
S360=HuggingFaceTB/SmolLM2-360M-Instruct
S17=HuggingFaceTB/SmolLM2-1.7B-Instruct
TEACHER=Qwen/Qwen2.5-7B-Instruct

# evaluate a model unless its result exists:  evaluate NAME MODEL [evaluate.py options]
evaluate() {
    name=$1; model=$2; shift 2
    [ -f results/$name.json ] && { echo "skip evaluate $name (done)"; return; }
    python evaluate.py --model $model --name $name "$@"
}

# train one arm and evaluate it:  run NAME MODEL [train.py options]
run() {
    name=$1; model=$2; shift 2
    if [ -f runs/$name/train_info.json ]; then
        echo "skip train $name (done)"
    else
        python train.py --student $model --name $name "$@"
    fi
    evaluate $name $model --adapter runs/$name
}

# 1. data and teacher labels
[ -f data/test.jsonl ]   || python data.py
[ -f data/labels.jsonl ] || python label.py

# 2. references: teacher, and each student before any training
evaluate teacher          $TEACHER
evaluate qwen1.5_zeroshot $Q15
evaluate qwen0.5_zeroshot $Q05
evaluate smol360_zeroshot $S360
evaluate smol1.7_zeroshot $S17

# 3. training data design: natural vs stratified mix, three seeds each
for seed in 0 1 2; do
    run qwen1.5_natural_ce_s$seed $Q15 --mix natural    --loss ce --seed $seed
    run qwen1.5_strat_ce_s$seed   $Q15 --mix stratified --loss ce --seed $seed
done

# 4. distillation strategy: add forward or reverse KL on teacher logits
run qwen1.5_strat_fkl_s0 $Q15 --mix stratified --loss fkl
run qwen1.5_strat_rkl_s0 $Q15 --mix stratified --loss rkl

# 5. label filtering and amount of data
run qwen1.5_strat_ce_unfiltered_s0 $Q15 --mix stratified --loss ce --unfiltered
run qwen1.5_strat_ce_n500_s0       $Q15 --mix stratified --loss ce --n 500
run qwen1.5_strat_ce_n1000_s0      $Q15 --mix stratified --loss ce --n 1000
run qwen1.5_strat_ce_n2000_s0      $Q15 --mix stratified --loss ce --n 2000

# 6. student size and family
run smol360_strat_ce_s0 $S360 --mix stratified --loss ce
run qwen0.5_strat_ce_s0 $Q05  --mix stratified --loss ce
run smol1.7_strat_ce_s0 $S17  --mix stratified --loss ce

# 7. tables
python report.py
