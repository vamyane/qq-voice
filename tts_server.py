# -*- coding: utf-8 -*-
"""本地 TTS 服务 127.0.0.1:11437 → 输出目录（默认 ./audio，可用 TTS_OUT_DIR 指定）

主引擎：edge-tts（微软在线神经语音，mp3，真人感）
兜底：Windows SAPI pyttsx3（离线，机械音，网络/接口故障时才用）

接口保持不变：
    GET  /health                    健康检查
    POST /say   {"text":"...", "rate":175, "voice":"xiaoxiao", "engine":"edge"}
        返回   {"ok":true,"file":"<OUT_DIR>/tts_xxx.mp3",
                "name":"tts_xxx.mp3","bytes":12345,"engine":"edge","voice":"..."}

兼容：rate 仍是 SAPI 的 175 语速基准，内部换算成 edge 的百分比。
"""
import json
import os
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("TTS_PORT", "11437"))
OUT_DIR = os.environ.get("TTS_OUT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio")
os.makedirs(OUT_DIR, exist_ok=True)
lock = threading.Lock()

# 微软神经音色别名 → 全名
VOICES = {
    "xiaoxiao": "zh-CN-XiaoxiaoNeural",       # 晓晓 温柔自然（默认）
    "xiaoyi": "zh-CN-XiaoyiNeural",           # 晓伊 活泼少女
    "yunxi": "zh-CN-YunxiNeural",             # 云希 年轻男声
    "yunjian": "zh-CN-YunjianNeural",         # 云健 浑厚男声
    "yunyang": "zh-CN-YunyangNeural",         # 云扬 播音男声
    "yunxia": "zh-CN-YunxiaNeural",           # 云夏 少年音
    "xiaobei": "zh-CN-liaoning-XiaobeiNeural",  # 晓北 东北女
    "xiaoni": "zh-CN-shaanxi-XiaoniNeural",     # 晓妮 陕西女
}
DEFAULT_VOICE = os.environ.get("TTS_VOICE", "xiaoxiao")

CFG_PATH = os.environ.get("TTS_CONFIG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_config.json")


def load_cfg():
    """可选配置，改这个文件就能换音色/语速，不用动代码。"""
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[tts] 配置读取失败，用默认值: {e}", flush=True)
    return {}


def rate_to_pct(rate):
    """SAPI 175 wpm → edge 百分比，如 210 → +20%。"""
    try:
        r = float(rate)
    except (TypeError, ValueError):
        r = 175.0
    pct = (r / 175.0 - 1.0) * 100.0
    pct = max(-50.0, min(100.0, pct))
    return "%+d%%" % round(pct)


def synth_edge(text, path, voice="xiaoxiao", rate=175, pitch="+0Hz"):
    """微软在线神经语音 → mp3。1~3 秒出结果。"""
    import asyncio
    import edge_tts

    v = VOICES.get(voice, voice)
    if not v.endswith("Neural"):
        v = VOICES.get(DEFAULT_VOICE, VOICES["xiaoxiao"])

    async def _run():
        c = edge_tts.Communicate(text, v, rate=rate_to_pct(rate), pitch=pitch)
        await c.save(path)

    asyncio.run(_run())
    if not os.path.exists(path) or os.path.getsize(path) < 500:
        raise RuntimeError("edge-tts 返回空音频")
    return v


def synth_sapi(text, path, rate=175, volume=100):
    """离线兜底：Windows SAPI Huihui。"""
    import pyttsx3

    with lock:
        engine = pyttsx3.init()
        for v in engine.getProperty("voices"):
            if "Huihui" in str(v.id) or "Chinese" in str(v.name):
                engine.setProperty("voice", v.id)
                break
        engine.setProperty("rate", int(rate))
        engine.setProperty("volume", int(volume))
        engine.save_to_file(text, path)
        engine.runAndWait()
        engine.stop()
    if not os.path.exists(path) or os.path.getsize(path) < 500:
        raise RuntimeError("SAPI 返回空音频")
    return "SAPI-Huihui"


def synth(text, rate=175, voice=None, engine=None, volume=100):
    cfg = load_cfg()
    voice = voice or cfg.get("voice") or DEFAULT_VOICE
    engine = (engine or cfg.get("engine") or "edge").lower()
    rate = rate or cfg.get("rate") or 175

    tag = uuid.uuid4().hex[:12]
    errs = []

    if engine in ("edge", "auto"):
        name = f"tts_{tag}.mp3"
        path = os.path.join(OUT_DIR, name)
        try:
            used = synth_edge(text, path, voice=voice, rate=rate)
            return path, name, "edge", used
        except Exception as e:
            errs.append(f"edge: {e}")
            print(f"[tts] edge 失败，回退 SAPI：{e}", flush=True)
            traceback.print_exc()
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            if engine == "edge" and cfg.get("no_fallback"):
                raise RuntimeError("; ".join(errs))

    name = f"tts_{tag}.wav"
    path = os.path.join(OUT_DIR, name)
    try:
        used = synth_sapi(text, path, rate=rate, volume=volume)
        return path, name, "sapi", used
    except Exception as e:
        errs.append(f"sapi: {e}")
        raise RuntimeError("; ".join(errs))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("[tts] " + (fmt % args), flush=True)

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            try:
                import edge_tts
                ver = edge_tts.__version__
            except Exception:
                ver = None
            self._send(200, {
                "ok": True,
                "out": OUT_DIR,
                "engine": load_cfg().get("engine", "edge"),
                "voice": load_cfg().get("voice", DEFAULT_VOICE),
                "edge_tts": ver,
                "voices": list(VOICES),
            })
        elif self.path == "/voices":
            self._send(200, {"ok": True, "default": DEFAULT_VOICE, "voices": VOICES})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/say":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            text = str(body.get("text") or "").strip()
            if not text:
                self._send(400, {"error": "text required"})
                return
            path, name, eng, used = synth(
                text,
                rate=body.get("rate") or 175,
                voice=body.get("voice"),
                engine=body.get("engine"),
                volume=body.get("volume") or 100,
            )
            self._send(200, {
                "ok": True,
                "file": path,
                "name": name,
                "bytes": os.path.getsize(path),
                "engine": eng,
                "voice": used,
            })
        except Exception as exc:
            traceback.print_exc()
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    cfg = load_cfg()
    print(f"[tts] listening http://127.0.0.1:{PORT} out={OUT_DIR}", flush=True)
    print(f"[tts] engine={cfg.get('engine', 'edge')} voice={cfg.get('voice', DEFAULT_VOICE)}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
