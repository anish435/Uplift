"""Local Ollama inference and inspection of the campaign's actual media."""

import base64
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def object_schema(**fields):
    return {
        "type": "object", "properties": fields, "required": list(fields),
        "additionalProperties": False,
    }


STRING = {"type": "string"}


def array_schema(items):
    return {"type": "array", "items": items}


class Ollama:
    def __init__(self, url, model):
        self.url = url.rstrip("/")
        self.model = model
        self.calls = []

    def ask(self, stage, instructions, evidence, schema, max_tokens=1200):
        message = {"role": "user", "content": json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))}
        options = {"temperature": 0, "num_ctx": 4096, "num_predict": max_tokens}
        payload = {
            "model": self.model, "stream": False, "think": False, "format": schema,
            "options": options,
            "messages": [{"role": "system", "content": instructions}, message],
        }
        request = Request(
            f"{self.url}/api/chat", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=240) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {exc.read().decode()}") from exc
        except URLError as exc:
            raise RuntimeError(f"Cannot reach Ollama at {self.url}: {exc.reason}") from exc
        content = result["message"]["content"]
        self.calls.append({
            "provider": "Ollama", "model": result.get("model", self.model), "stage": stage,
            "input_tokens": result.get("prompt_eval_count", 0),
            "output_tokens": result.get("eval_count", 0),
            "response": content,
            "duration_ms": round(result.get("total_duration", 0) / 1_000_000),
        })
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            detail = f"{result.get('done_reason')}, {result.get('eval_count')} output tokens"
            raise RuntimeError(f"{stage} returned invalid JSON ({detail}): {content[-280:]!r}") from exc


def timestamp(ms):
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02}:{seconds:02}" + (f".{millis:03}" if millis else "")


def load_frames(dataset, media_path, segments):
    import cv2

    path = (dataset / media_path).resolve()
    if not path.is_relative_to(dataset.resolve()) or not path.is_file():
        raise ValueError(f"Invalid campaign media path: {media_path}")

    def image_bytes(frame):
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError(f"Could not encode {path.name}")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not decode {path.name}")
        return [{"frame_id": 1, "reference": path.name}], (image_bytes(frame),)

    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"Could not open {path.name}")
        duration_ms = int(frame_count * 1000 / fps)
        segment = max(segments, key=lambda row: row["cta_clicks"] or 0, default=None)
        at_ms = (segment["segment_start_ms"] + segment["segment_end_ms"]) // 2 if segment else duration_ms // 2
        frame_index = min(int(at_ms * fps / 1000), frame_count - 1)
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not decode frame from {path.name}")
        actual_ms = round(1000 * frame_index / fps)
        meta = {"frame_id": 1, "at": timestamp(actual_ms), "reference": timestamp(actual_ms)}
        if segment:
            meta.update({
                "reference": f"{timestamp(segment['segment_start_ms'])}–{timestamp(segment['segment_end_ms'])}",
                "segment_id": segment["segment_report_id"],
                "cta_clicks": segment["cta_clicks"],
            })
        return [meta], (image_bytes(frame),)
    finally:
        capture.release()


def recognize_windows_text(image):
    script = Path(__file__).with_name("windows_ocr.ps1")
    with tempfile.TemporaryDirectory(prefix="campaign-ocr-") as directory:
        frame = Path(directory) / "frame.jpg"
        frame.write_bytes(base64.b64decode(image))
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script),
             "-ImagePath", str(frame)],
            capture_output=True, encoding="utf-8", timeout=30,
        )
        if result.returncode:
            raise RuntimeError(f"Windows OCR failed: {result.stderr.strip()}")
        return result.stdout.strip()
