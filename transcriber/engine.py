"""Transcription jobs: one worker thread runs them in order, so a 2-CPU server
handles one file at a time and the page shows its place in the queue.

Jobs live in memory for an hour; the uploaded file is deleted as soon as its
audio is decoded.
"""

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from django.conf import settings

SAMPLE_RATE = 16000
KEEP_SECONDS = 3600


class Rejected(Exception):
    """The job can't be taken; the message is shown to the user."""


@dataclass
class Job:
    id: str
    ip: str
    name: str
    created: float = field(default_factory=time.time)
    status: str = "queued"  # queued → working → done | failed
    duration: float = 0.0
    done_seconds: float = 0.0
    segments: list = field(default_factory=list)
    error: str = ""
    language_probability: float = 0.0
    elapsed: float = 0.0

    def json(self, position: int | None) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "name": self.name,
            "position": position,
            "duration": round(self.duration, 1),
            "progress": round(min(self.done_seconds / self.duration, 1), 3) if self.duration else 0,
            "segments": self.segments,
            "text": " ".join(s["text"] for s in self.segments),
            "error": self.error,
            "elapsed": round(self.elapsed, 1),
        }


class Engine:
    def __init__(self, transcribe=None, decode=None):
        # Injectable for tests; the real ones load faster-whisper lazily.
        self._transcribe = transcribe
        self._decode = decode
        self._model = None
        self.jobs: dict[str, Job] = {}
        self.queue: deque[tuple[Job, Path]] = deque()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.worker = None

    # ---- intake -----------------------------------------------------------

    def submit(self, path: Path, name: str, ip: str) -> Job:
        with self.lock:
            self._forget_old()
            hour_ago = time.time() - 3600
            recent = sum(1 for j in self.jobs.values() if j.ip == ip and j.created > hour_ago)
            if recent >= settings.JOBS_PER_HOUR_PER_IP:
                raise Rejected("وصلت للحد المسموح بالساعة. جرّب بعد شوي.")
            if len(self.queue) >= settings.MAX_QUEUE:
                raise Rejected("في كتير ملفات عم تستنى هلق. جرّب بعد دقيقتين.")
            job = Job(id=uuid.uuid4().hex[:16], ip=ip, name=name[:120])
            self.jobs[job.id] = job
            self.queue.append((job, path))
            self._ensure_worker()
        self.wake.set()
        return job

    def status(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            position = None
            for i, (queued, _) in enumerate(self.queue):
                if queued is job:
                    position = i + 1
            return job.json(position)

    # ---- work -------------------------------------------------------------

    def _ensure_worker(self):
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._run, name="transcriber", daemon=True)
            self.worker.start()

    def _run(self):
        while True:
            with self.lock:
                item = self.queue.popleft() if self.queue else None
            if item is None:
                self.wake.wait(timeout=30)
                self.wake.clear()
                continue
            self.process(*item)

    def process(self, job: Job, path: Path):
        job.status = "working"
        started = time.time()
        try:
            try:
                audio = self.decode(path)
            except Exception:
                raise Rejected("ما قدرنا نقرا الصوت من هالملف. جرّب ملف فيديو أو صوت تاني.")
            finally:
                path.unlink(missing_ok=True)
            job.duration = len(audio) / SAMPLE_RATE
            if job.duration < 0.5:
                raise Rejected("الملف ما فيه صوت.")
            if job.duration > settings.MAX_AUDIO_SECONDS:
                raise Rejected(f"الملف أطول من {settings.MAX_AUDIO_SECONDS // 60} دقائق. قصّو وجرّب مرة تانية.")
            for seg in self.transcribe(audio):
                job.segments.append(seg)
                job.done_seconds = seg["end"]
            job.status = "done"
        except Rejected as e:
            job.status, job.error = "failed", str(e)
        except Exception:
            job.status, job.error = "failed", "صار خطأ أثناء التحويل. جرّب مرة تانية."
        finally:
            job.elapsed = time.time() - started

    def decode(self, path: Path):
        if self._decode:
            return self._decode(path)
        from faster_whisper import decode_audio

        return decode_audio(str(path), sampling_rate=SAMPLE_RATE)

    def transcribe(self, audio):
        if self._transcribe:
            yield from self._transcribe(audio)
            return
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                settings.MODEL_PATH, device="cpu", compute_type="int8", cpu_threads=settings.MODEL_THREADS
            )
        segments, _ = self._model.transcribe(
            audio, language="ar", beam_size=1, vad_filter=True, condition_on_previous_text=False
        )
        for s in segments:
            text = s.text.strip()
            if text:
                yield {"start": round(s.start, 2), "end": round(s.end, 2), "text": text}

    def _forget_old(self):
        cutoff = time.time() - KEEP_SECONDS
        for job_id in [j.id for j in self.jobs.values() if j.created < cutoff and j.status in ("done", "failed")]:
            del self.jobs[job_id]


engine = Engine()


def srt(segments: list[dict]) -> str:
    def stamp(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    return "\n".join(
        f"{i}\n{stamp(s['start'])} --> {stamp(s['end'])}\n{s['text']}\n" for i, s in enumerate(segments, 1)
    )
