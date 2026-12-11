#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# asr.py and cer.py read config.yaml and corpora/ from the working directory.
cd "$SCRIPT_DIR/.."

# D0
python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d0_0" \
  --result-dir-path-root "tts_inference/result/pre-trained_d0_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d0_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d0_42" \
  --result-dir-path-root "tts_inference/result/pre-trained_d0_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d0_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d0_271828" \
  --result-dir-path-root "tts_inference/result/pre-trained_d0_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d0_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1


# D1
python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d1_0" \
  --result-dir-path-root "tts_inference/result/pre-trained_d1_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d1_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d1_42" \
  --result-dir-path-root "tts_inference/result/pre-trained_d1_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d1_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d1_271828" \
  --result-dir-path-root "tts_inference/result/pre-trained_d1_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d1_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1


# D2
python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d2_0" \
  --result-dir-path-root "tts_inference/result/pre-trained_d2_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d2_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d2_42" \
  --result-dir-path-root "tts_inference/result/pre-trained_d2_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d2_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_d2_271828" \
  --result-dir-path-root "tts_inference/result/pre-trained_d2_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_d2_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
