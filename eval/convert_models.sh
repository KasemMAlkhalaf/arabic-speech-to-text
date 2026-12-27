#!/bin/sh
# Convert the Hugging Face (transformers) checkpoints to CTranslate2 int8, the
# format faster-whisper runs on a CPU. Runs in a throwaway container because
# the converter needs PyTorch:
#   sh eval/convert_models.sh
set -e
docker run --rm -v "$(pwd)/models:/out" python:3.12-slim sh -c '
  pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu &&
  pip install -q --no-cache-dir "ctranslate2==4.9.4" transformers sentencepiece &&
  for m in oddadmix/whisper-small-arabic-dialectal-v2 otozz/whisper-small-dialect_levantine; do
    ct2-transformers-converter --model "$m" --output_dir "/out/$(basename "$m")-ct2" \
      --quantization int8
  done'
# The Levantine checkpoint ships no tokenizer, so the converter writes a broken
# vocabulary: use the standard Whisper one (same 51,865 tokens) and tokenizer.
cp models/whisper-small-arabic-dialectal-v2-ct2/vocabulary.json models/whisper-small-dialect_levantine-ct2/
curl -sL -o models/whisper-small-arabic-dialectal-v2-ct2/tokenizer.json https://huggingface.co/oddadmix/whisper-small-arabic-dialectal-v2/resolve/main/tokenizer.json
curl -sL -o models/whisper-small-dialect_levantine-ct2/tokenizer.json https://huggingface.co/Systran/faster-whisper-small/resolve/main/tokenizer.json
