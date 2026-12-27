import json
import tempfile
from functools import lru_cache
from pathlib import Path

from django.conf import settings
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from . import engine as engine_module
from .engine import Rejected, srt


@lru_cache(maxsize=1)
def benchmark() -> dict:
    path = Path(settings.BASE_DIR) / "eval" / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _ip(request) -> str:
    # Behind Caddy: the client is the first address it forwards.
    forwarded = request.META.get("HTTP_X_FORWARDED_FOR", "")
    return forwarded.split(",")[0].strip() or request.META.get("REMOTE_ADDR", "")


@require_GET
def index(request):
    results = benchmark()
    chosen = next((r for r in results.values() if r.get("ref", "").endswith(Path(settings.MODEL_PATH).name)), None)
    rows = sorted(results.items(), key=lambda kv: kv[1]["wer"])
    return render(
        request,
        "index.html",
        {
            "rows": rows,
            "chosen": chosen,
            "max_minutes": settings.MAX_AUDIO_SECONDS // 60,
            "max_mb": settings.MAX_UPLOAD_MB,
        },
    )


@csrf_exempt
@require_POST
def create_job(request):
    upload = request.FILES.get("file")
    if upload is None:
        return JsonResponse({"error": "اختار ملف فيديو أو صوت."}, status=422)
    if upload.size > settings.MAX_UPLOAD_MB * 1024 * 1024:
        return JsonResponse({"error": f"الملف أكبر من {settings.MAX_UPLOAD_MB} ميغا."}, status=422)
    suffix = Path(upload.name or "").suffix.lower()[:8]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="stt-") as tmp:
        for chunk in upload.chunks():
            tmp.write(chunk)
    try:
        job = engine_module.engine.submit(Path(tmp.name), upload.name or "recording", _ip(request))
    except Rejected as e:
        Path(tmp.name).unlink(missing_ok=True)
        return JsonResponse({"error": str(e)}, status=429)
    return JsonResponse(engine_module.engine.status(job.id), status=201)


@require_GET
def job(request, job_id):
    data = engine_module.engine.status(job_id)
    if data is None:
        return JsonResponse({"error": "ما لقينا هالمهمة. يمكن انتهت مدتها."}, status=404)
    return JsonResponse(data)


@require_GET
def download(request, job_id, fmt):
    data = engine_module.engine.status(job_id)
    if data is None or data["status"] != "done" or fmt not in ("txt", "srt"):
        return JsonResponse({"error": "مو جاهز."}, status=404)
    body = data["text"] + "\n" if fmt == "txt" else srt(data["segments"])
    response = HttpResponse(body, content_type="text/plain; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="transcript.{fmt}"'
    return response


def up(request):
    return HttpResponse("ok", content_type="text/plain")
