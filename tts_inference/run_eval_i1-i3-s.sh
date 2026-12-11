#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESEARCH_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

# I1
python "$SCRIPT_DIR/infer.py" \
  --condition i1 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i1_0/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i1_0"

python "$SCRIPT_DIR/infer.py" \
  --condition i1 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i1_42/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i1_42"

python "$SCRIPT_DIR/infer.py" \
  --condition i1 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i1_271828/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i1_271828"


# I2
python "$SCRIPT_DIR/infer.py" \
  --condition i2 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i2_0/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i2_0"

python "$SCRIPT_DIR/infer.py" \
  --condition i2 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i2_42/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i2_42"

python "$SCRIPT_DIR/infer.py" \
  --condition i2 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i2_271828/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i2_271828"


# I3
python "$SCRIPT_DIR/infer.py" \
  --condition i3 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i3_0/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i3_0"

python "$SCRIPT_DIR/infer.py" \
  --condition i3 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i3_42/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i3_42"

python "$SCRIPT_DIR/infer.py" \
  --condition i3 \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_i3_271828/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_i3_271828"


# Static
python "$SCRIPT_DIR/infer.py" \
  --condition static \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_static_0/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_static_0"

python "$SCRIPT_DIR/infer.py" \
  --condition static \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_static_42/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_static_42"

python "$SCRIPT_DIR/infer.py" \
  --condition static \
  --tts-model-dir "$RESEARCH_ROOT/output_dirs/pre-trained_static_271828/model" \
  --out-root "$SCRIPT_DIR/tts_data/pre-trained_static_271828"
