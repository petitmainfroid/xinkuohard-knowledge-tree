$ErrorActionPreference = "Stop"
Set-Location "C:\Users\jiangbingjian\Documents\kuoyang\fencneg"
$env:PYTHONUTF8 = "1"
python run_6w_openai_flow.py `
  --input input\renwu_400_questions.jsonl `
  --output output_renwu_400_difficulty_20260703 `
  --answer-max-tokens 32768 `
  --judge-max-tokens 32768 `
  --answer-batch-size 20 `
  --gt-answer-concurrency 10 `
  --qwen-answer-concurrency 10 `
  --judge-batch-size 20 `
  --timeout 900
