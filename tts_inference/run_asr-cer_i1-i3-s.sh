#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# asr.py and cer.py read config.yaml and corpora/ from the working directory.
cd "$SCRIPT_DIR/.."

# I1
python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i1_0" \
  --result-dir-path-root "tts_inference/result/pre-trained_i1_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i1_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i1_42" \
  --result-dir-path-root "tts_inference/result/pre-trained_i1_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i1_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i1_271828" \
  --result-dir-path-root "tts_inference/result/pre-trained_i1_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i1_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1


# I2
python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i2_0" \
  --result-dir-path-root "tts_inference/result/pre-trained_i2_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i2_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i2_42" \
  --result-dir-path-root "tts_inference/result/pre-trained_i2_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i2_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i2_271828" \
  --result-dir-path-root "tts_inference/result/pre-trained_i2_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i2_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1


# I3
python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i3_0" \
  --result-dir-path-root "tts_inference/result/pre-trained_i3_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i3_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i3_42" \
  --result-dir-path-root "tts_inference/result/pre-trained_i3_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i3_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_i3_271828" \
  --result-dir-path-root "tts_inference/result/pre-trained_i3_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_i3_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1


# Static
python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_static_0" \
  --result-dir-path-root "tts_inference/result/pre-trained_static_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_static_0" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_static_42" \
  --result-dir-path-root "tts_inference/result/pre-trained_static_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_static_42" \
  --subsets repetition continuation \
  --n-times-per-sample 1

python asr.py \
  --wav-dir-path-root "tts_inference/tts_data/pre-trained_static_271828" \
  --result-dir-path-root "tts_inference/result/pre-trained_static_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
python cer.py \
  --result-dir-path-root "tts_inference/result/pre-trained_static_271828" \
  --subsets repetition continuation \
  --n-times-per-sample 1
