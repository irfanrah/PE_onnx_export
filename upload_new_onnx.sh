#!/bin/bash
# Upload the re-exported ONNX set + README to PIA-SPACE-LAB/PE-Core-L14-336 under new_onnx/.
# Requires `hf auth login` (write token for PIA-SPACE-LAB). Nothing in onnx/ or the top-level
# PE-Core-L14-336.onnx is touched.
set -e
cd "$(dirname "$0")"
SRC=new_onnx
REPO=PIA-SPACE-LAB/PE-Core-L14-336
for f in PE-Core-L14-336_vision.onnx PE-Core-L14-336_text.onnx PE-Core-L14-336_monolith.onnx \
         PE-Core-L14-336_monolith.data PE-Core-L14-336_logit_scale.onnx; do
  [ -f "$SRC/$f" ] || { echo "missing $SRC/$f"; exit 1; }
done
cp new_onnx_README.md "$SRC/README.md"; (cd "$SRC" && sha256sum -c SHA256SUMS >/dev/null)
hf upload "$REPO" "$SRC" new_onnx --repo-type model \
  --include "*.onnx" --include "*.data" --include "README.md" --include "SHA256SUMS" \
  --commit-message "new_onnx: re-export without per-layer NaN guard (TensorRT fuses attention; outputs bit-identical)"
echo UPLOAD_DONE
