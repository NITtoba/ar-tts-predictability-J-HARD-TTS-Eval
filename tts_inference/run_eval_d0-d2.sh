#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESEARCH_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

# D0
python "$SCRIPT_DIR/infer.py" \
  --condition d0 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d0_0/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d0_0"

python "$SCRIPT_DIR/infer.py" \
  --condition d0 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d0_42/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d0_42"

python "$SCRIPT_DIR/infer.py" \
  --condition d0 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d0_271828/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d0_271828"


# D1
python "$SCRIPT_DIR/infer.py" \
  --condition d1 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d1_0/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d1_0"

python "$SCRIPT_DIR/infer.py" \
  --condition d1 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d1_42/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d1_42"

python "$SCRIPT_DIR/infer.py" \
  --condition d1 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d1_271828/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d1_271828"


# D2
python "$SCRIPT_DIR/infer.py" \
  --condition d2 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d2_0/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d2_0"

python "$SCRIPT_DIR/infer.py" \
  --condition d2 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d2_42/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d2_42"

python "$SCRIPT_DIR/infer.py" \
  --condition d2 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_d2_271828/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_d2_271828"
