set -x
cd /workspace/fl
BATCH=4 KEEP=5 MAXC=30000 python3 rerank_and_gen.py cands_all97.jsonl /workspace/rr_fl /workspace/lora_fl /workspace/fl/out_all97.jsonl > log_all97.txt 2>&1
echo ALL_DONE
