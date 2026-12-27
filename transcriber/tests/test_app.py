import time
from pathlib import Path
from unittest import mock

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, override_settings

from transcriber import engine as engine_module
from transcriber.engine import Engine, srt


def fake_decode(path: Path):
    data = Path(path).read_bytes()
    if data.startswith(b"bad"):
        raise ValueError("not audio")
    seconds = int(data.decode() or "0")  # the test "file" says how long it is
    return np.zeros(seconds * 16000, dtype=np.float32)


def fake_transcribe(audio):
    seconds = len(audio) / 16000
    t = 0.0
    while t < seconds:
        end = min(t + 5, seconds)
        yield {"start": t, "end": end, "text": f"مقطع {int(t // 5) + 1}"}
        t = end


@override_settings(MAX_AUDIO_SECONDS=180, MAX_QUEUE=3, JOBS_PER_HOUR_PER_IP=4)
class AppTest(SimpleTestCase):
    def setUp(self):
        self.engine = Engine(transcribe=fake_transcribe, decode=fake_decode)
        patcher = mock.patch.object(engine_module, "engine", self.engine)
        patcher.start()
        self.addCleanup(patcher.stop)

    def upload(self, content: bytes, name="clip.mp4", ip="1.2.3.4"):
        f = SimpleUploadedFile(name, content, content_type="video/mp4")
        return self.client.post("/api/jobs", {"file": f}, HTTP_X_FORWARDED_FOR=ip)

    def wait(self, job_id):
        for _ in range(100):
            data = self.client.get(f"/api/jobs/{job_id}").json()
            if data["status"] in ("done", "failed"):
                return data
            time.sleep(0.02)
        self.fail("job did not finish")

    def test_page(self):
        r = self.client.get("/")
        self.assertContains(r, "تحويل الكلام العربي إلى نص")

    def test_transcribes_a_file_and_offers_subtitles(self):
        r = self.upload(b"12")
        self.assertEqual(r.status_code, 201)
        data = self.wait(r.json()["id"])
        self.assertEqual(data["status"], "done")
        self.assertEqual(data["text"], "مقطع 1 مقطع 2 مقطع 3")
        self.assertEqual(data["duration"], 12)
        self.assertEqual(data["progress"], 1)
        sub = self.client.get(f"/api/jobs/{data['id']}/srt")
        self.assertIn("00:00:05,000 --> 00:00:10,000\nمقطع 2", sub.content.decode())
        self.assertEqual(self.client.get(f"/api/jobs/{data['id']}/txt").content.decode(), "مقطع 1 مقطع 2 مقطع 3\n")

    def test_the_upload_is_deleted_once_read(self):
        r = self.upload(b"3")
        self.wait(r.json()["id"])
        self.assertFalse(any(p.name.startswith("stt-") for p in Path(__import__("tempfile").gettempdir()).glob("stt-*.mp4")))

    def test_rejects_long_bad_and_missing_files(self):
        long = self.wait(self.upload(b"600").json()["id"])
        self.assertEqual(long["status"], "failed")
        self.assertIn("أطول", long["error"])
        bad = self.wait(self.upload(b"bad bytes").json()["id"])
        self.assertIn("ما قدرنا نقرا", bad["error"])
        self.assertEqual(self.client.post("/api/jobs").status_code, 422)
        self.assertEqual(self.client.get("/api/jobs/nope").status_code, 404)

    def test_limits_per_visitor(self):
        for _ in range(4):
            self.wait(self.upload(b"1", ip="9.9.9.9").json()["id"])
        r = self.upload(b"1", ip="9.9.9.9")
        self.assertEqual(r.status_code, 429)
        self.assertEqual(self.upload(b"1", ip="8.8.8.8").status_code, 201)

    def test_srt_times(self):
        self.assertEqual(
            srt([{"start": 3661.5, "end": 3662.25, "text": "مرحبا"}]),
            "1\n01:01:01,500 --> 01:01:02,250\nمرحبا\n",
        )
