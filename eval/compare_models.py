"""Score Whisper checkpoints on held-out dialect clips (eval-data/lahgtna).

Word and character error rates after Arabic normalisation, per dialect, and the
speed on 2 CPU threads (the server's size). Writes eval/results.json.

    python eval/compare_models.py
"""

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
from faster_whisper import WhisperModel, decode_audio

ROOT = Path(__file__).resolve().parent.parent
BEAM = 1  # greedy, as the app runs it: about twice as fast as beam search on a CPU
DATA = ROOT / "eval-data" / "lahgtna"
MODELS = {
    "whisper-base (OpenAI)": "Systran/faster-whisper-base",
    "whisper-small (OpenAI)": "Systran/faster-whisper-small",
    "small, 13 dialects (Lahgtna)": str(ROOT / "models" / "whisper-small-arabic-dialectal-v2-ct2"),
    "small, Levantine (MASC)": str(ROOT / "models" / "whisper-small-dialect_levantine-ct2"),
}

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def normalize(text: str) -> str:
    """Strip diacritics and tatweel, fold letter variants, drop punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text).translate(_FOLD)
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return " ".join(text.split())


def transcribe(model: WhisperModel, audio) -> str:
    segments, _ = model.transcribe(audio, language="ar", beam_size=BEAM, condition_on_previous_text=False)
    return " ".join(s.text for s in segments)


def main() -> None:
    index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    audio = {i["file"]: decode_audio(str(DATA / i["file"])) for i in index}
    total_sec = sum(len(a) for a in audio.values()) / 16000
    print(f"{len(index)} clips, {total_sec / 60:.1f} min of audio", flush=True)
    # One minute of real speech for the speed test.
    minute = np.concatenate([audio[i["file"]] for i in index if i["dialect"] == "sy"])[: 16000 * 60]

    only = set(sys.argv[1:])
    out_path = ROOT / "eval" / "results.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for name, ref in MODELS.items():
        if only and name not in only:
            continue
        if not ref.startswith("Systran") and not Path(ref).exists():
            print("skip", name, "(not converted)")
            continue
        model = WhisperModel(ref, device="cpu", compute_type="int8", cpu_threads=4)
        refs, hyps, by = [], [], {}
        t = time.time()
        for item in index:
            h = normalize(transcribe(model, audio[item["file"]]))
            r = normalize(item["text"])
            refs.append(r)
            hyps.append(h)
            by.setdefault(item["dialect"], ([], []))
            by[item["dialect"]][0].append(r)
            by[item["dialect"]][1].append(h)
        elapsed = time.time() - t
        # Speed on an otherwise idle CPU: warm up, then the best of two runs.
        speed_model = WhisperModel(ref, device="cpu", compute_type="int8", cpu_threads=2)
        transcribe(speed_model, minute[: 16000 * 5])
        runs = []
        for _ in range(2):
            t2 = time.time()
            transcribe(speed_model, minute)
            runs.append(time.time() - t2)
        sec_per_min = min(runs)
        results[name] = {
            "ref": ref.replace(str(ROOT), "."),
            "wer": round(jiwer.wer(refs, hyps), 4),
            "cer": round(jiwer.cer(refs, hyps), 4),
            "by_dialect": {d: {"wer": round(jiwer.wer(r, h), 4), "cer": round(jiwer.cer(r, h), 4), "clips": len(r)}
                           for d, (r, h) in by.items()},
            "seconds_per_audio_minute_2_threads": round(sec_per_min, 1),
            "eval_seconds_4_threads": round(elapsed),
        }
        print(name, json.dumps({k: results[name][k] for k in ("wer", "cer", "seconds_per_audio_minute_2_threads")}),
              {d: v["wer"] for d, v in results[name]["by_dialect"].items()}, flush=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
