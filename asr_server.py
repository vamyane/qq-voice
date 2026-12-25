# -*- coding: utf-8 -*-
"""本地 ASR 服务：FunASR SenseVoiceSmall，127.0.0.1:11436。

环境变量：ASR_PORT（默认 11436）、ASR_MODEL（默认 iic/SenseVoiceSmall）、ASR_DEVICE（默认 cpu）。
接口：GET /health；POST /asr {"audio_base64": "...", "suffix": ".wav", "language": "zh"} → {"ok": true, "text": "..."}
"""
import base64
import json
import os
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("ASR_PORT", "11436"))
MODEL_ID = os.environ.get("ASR_MODEL", "iic/SenseVoiceSmall")
DEVICE = os.environ.get("ASR_DEVICE", "cpu")
model = None
lock = threading.Lock()


def get_model():
    global model
    with lock:
        if model is None:
            from funasr import AutoModel
            model = AutoModel(model=MODEL_ID, trust_remote_code=True, device=DEVICE, disable_update=True)
    return model


def clean(text):
    import re
    text = re.sub(r"<\|[^|]+\|>", "", text or "")
    return text.strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("[asr] " + (fmt % args), flush=True)

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "loaded": model is not None})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/asr":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            raw = body.get("audio_base64")
            if not raw:
                self._send(400, {"error": "audio_base64 required"})
                return
            suffix = body.get("suffix") or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(base64.b64decode(raw))
                path = f.name
            try:
                res = get_model().generate(input=path, language=body.get("language") or "zh", use_itn=True)
                text = clean(res[0].get("text", "") if res else "")
            finally:
                try: os.unlink(path)
                except Exception: pass
            self._send(200, {"ok": True, "text": text})
        except Exception as exc:
            traceback.print_exc()
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    print(f"[asr] loading model...", flush=True)
    get_model()
    print(f"[asr] listening http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
