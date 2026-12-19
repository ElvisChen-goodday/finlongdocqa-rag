set -e
cd "${FDL_HOME:-.}"
mkdir -p "${FDL_RESULTS_DIR:-results}"
BATCH=4 KEEP=5 MAXC=30000 python3 code/rerank_and_gen.py   "${FDL_LORA_DIR:-lora}/cands_all97.jsonl"   "${RR_DIR:-models/rr_fl}"   "${ADAPTER_DIR:-models/lora_fl}"   "${FDL_RESULTS_DIR:-results}/out_all97.jsonl"   > "${FDL_RESULTS_DIR:-results}/log_all97.txt" 2>&1
echo ALL_DONE
