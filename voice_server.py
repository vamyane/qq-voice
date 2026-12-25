# -*- coding: utf-8 -*-
"""多音色切换的本地语音服务 127.0.0.1:11438

在「GPT-SoVITS 声音克隆」与「edge-tts 微软神经音色」之间按配置切换，一个 HTTP 接口统一对外：

    GET  /health                健康检查
    GET  /engines               列出音色（含当前选中、是否可用）
    POST /select   {"id": "…"}  切换默认音色（保存到状态文件，重启后仍生效）
    POST /say      {"text": "…", "speed": 1.0}
        返回 {"ok": true, "file": "<OUT_DIR>/voice_xxx.wav", "name": "…", "engine": "<id>", "bytes": 12345}

音色定义在 voices.json（可用 VOICE_CONFIG 指定路径），格式见 voices.example.json：
    {"selected": "edge-xiaoxiao", "voices": [
        {"id": "edge-xiaoxiao", "name": "微软晓晓", "type": "edge", "voice": "zh-CN-XiaoxiaoNeural"},
        {"id": "my-clone", "name": "我的克隆音色", "type": "clone",
         "gpt": "GPT-SoVITS/GPT_weights/my.ckpt", "sovits": "GPT-SoVITS/SoVITS_weights/my.pth",
         "ref": "refs/ref.wav", "ref_text": "参考音频里说的那句话"}
    ]}

说明：
- 只有真的调用 clone 音色时才会 import GPT-SoVITS / torch（需要另装 GPT-SoVITS，路径由 GPT_SOVITS_DIR 指定，
  默认 ./GPT-SoVITS）。只用 edge 音色的话，装 edge-tts 就够了。
- 路径字段相对 voices.json 所在目录解析，也可直接写绝对路径。
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("VOICE_PORT", "11438"))
OUT_DIR = os.environ.get("VOICE_OUT_DIR") or os.path.join(HERE, "audio")
CONFIG_FILE = os.environ.get("VOICE_CONFIG") or os.path.join(HERE, "voices.json")
STATE_FILE = os.environ.get("VOICE_STATE") or (CONFIG_FILE + ".state.json")
SOVITS_DIR = os.environ.get("GPT_SOVITS_DIR") or os.path.join(HERE, "GPT-SoVITS")

VALID_TYPES = ("edge", "clone")


def _abs(base_dir: str, p: str) -> str:
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base_dir, p))


def normalize_voices(data, base_dir: str):
    """校验 voices 配置并补全路径。返回 (selected_id, {id: voice})；不合法时抛 ValueError。"""
    if not isinstance(data, dict) or not isinstance(data.get("voices"), list):
        raise ValueError('voices 配置必须是 {"voices": [...]} 结构')
    voices = {}
    for i, raw in enumerate(data["voices"]):
        if not isinstance(raw, dict):
            raise ValueError("voices[%d] 不是对象" % i)
        vid = str(raw.get("id") or "").strip()
        typ = str(raw.get("type") or "").strip().lower()
        if not vid:
            raise ValueError("voices[%d] 缺少 id" % i)
        if vid in voices:
            raise ValueError("重复的音色 id: " + vid)
        if typ not in VALID_TYPES:
            raise ValueError("%s: type 只能是 edge 或 clone" % vid)
        v = {"id": vid, "name": str(raw.get("name") or vid).strip(), "type": typ}
        if typ == "edge":
            if not raw.get("voice"):
                raise ValueError("%s: edge 音色需要 voice（如 zh-CN-XiaoxiaoNeural）" % vid)
            v["voice"] = str(raw["voice"])
        else:
            for k in ("gpt", "sovits", "ref"):
                if not raw.get(k):
                    raise ValueError("%s: clone 音色需要 %s" % (vid, k))
                v[k] = _abs(base_dir, str(raw[k]))
            v["ref_text"] = str(raw.get("ref_text") or "")
        voices[vid] = v
    if not voices:
        raise ValueError("voices 不能为空")
    selected = data.get("selected")
    if selected not in voices:
        selected = next(iter(voices))
    return selected, voices


def load_voices(path: str):
    with io.open(path, encoding="utf-8") as f:
        return normalize_voices(json.load(f), os.path.dirname(os.path.abspath(path)))


class VoiceService:
    def __init__(self, voices: dict, selected: str):
        self.voices = voices
        self.selected = selected
        self.loaded = None          # 当前已加载进 GPT-SoVITS 的 clone 音色 id
        self.lock = threading.RLock()
        self._sovits = None         # 延迟加载的 GPT-SoVITS 符号

    # ---------- 状态 ----------
    def available(self, vid: str) -> bool:
        v = self.voices[vid]
        if v["type"] == "edge":
            return True
        return all(os.path.exists(v[k]) for k in ("gpt", "sovits", "ref"))

    def restore_state(self) -> str:
        """状态文件里的选中项优先于 voices.json 的 selected。"""
        try:
            with io.open(STATE_FILE, encoding="utf-8") as f:
                saved = json.load(f).get("selected")
            if saved in self.voices:
                self.selected = saved
        except Exception:
            pass
        return self.selected

    def save_state(self):
        try:
            with io.open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump({"selected": self.selected}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # ---------- GPT-SoVITS（延迟导入） ----------
    def _ensure_sovits(self):
        if self._sovits is not None:
            return self._sovits
        if not os.path.isdir(SOVITS_DIR):
            raise RuntimeError("找不到 GPT-SoVITS 目录：%s（设置 GPT_SOVITS_DIR）" % SOVITS_DIR)
        sys.path.insert(0, SOVITS_DIR)
        sys.path.insert(0, os.path.join(SOVITS_DIR, "GPT_SoVITS"))
        os.chdir(SOVITS_DIR)
        import torch  # noqa: F401（供下游使用）
        import soundfile as sf
        from GPT_SoVITS.inference_webui import (
            change_gpt_weights,
            change_sovits_weights,
            get_tts_wav,
        )
        try:
            from tools.acceleration import flash_attention_available
        except Exception:  # 旧版 GPT-SoVITS 没有这个模块
            def flash_attention_available(*_args, **_kwargs):
                return False
        self._sovits = {
            "sf": sf,
            "torch": torch,
            "change_gpt_weights": change_gpt_weights,
            "change_sovits_weights": change_sovits_weights,
            "get_tts_wav": get_tts_wav,
            "flash_attention_available": flash_attention_available,
        }
        return self._sovits

    def _load_clone(self, vid: str):
        v = self.voices[vid]
        if self.loaded == vid:
            return
        for k in ("gpt", "sovits", "ref"):
            if not os.path.exists(v[k]):
                raise RuntimeError("%s 的 %s 文件不存在：%s" % (vid, k, v[k]))
        sv = self._ensure_sovits()
        with self.lock:
            print("[voice] switching clone: %s gpt=%s sovits=%s"
                  % (vid, os.path.basename(v["gpt"]), os.path.basename(v["sovits"])), flush=True)
            sv["change_gpt_weights"](gpt_path=v["gpt"])
            sv["change_sovits_weights"](sovits_path=v["sovits"])
            self.loaded = vid
        print("[voice] ready: %s" % vid, flush=True)

    # ---------- 合成 ----------
    def _synth_edge(self, vid: str, text: str, speed: float):
        import edge_tts

        v = self.voices[vid]
        # edge-tts 的 rate 是百分比字符串；speed 1.0 → +0%
        pct = max(-50, min(100, round((float(speed or 1.0) - 1.0) * 100)))
        rate = "%+d%%" % pct
        name = "voice_%s_%s.mp3" % (vid, uuid.uuid4().hex[:10])
        out = os.path.join(OUT_DIR, name)

        async def _run():
            await edge_tts.Communicate(text, v["voice"], rate=rate).save(out)

        asyncio.run(_run())
        if not os.path.exists(out) or os.path.getsize(out) == 0:
            raise RuntimeError("edge-tts 没有生成音频")
        return out, name

    def _synth_clone(self, vid: str, text: str, speed: float):
        v = self.voices[vid]
        self._load_clone(vid)
        sv = self._ensure_sovits()
        use_flash = False
        if sv["torch"].cuda.is_available():
            try:
                use_flash = bool(sv["flash_attention_available"]("cuda", sv["torch"].float16))
            except Exception:
                use_flash = False
        with self.lock:
            result = list(sv["get_tts_wav"](
                ref_wav_path=v["ref"],
                prompt_text=v["ref_text"],
                prompt_language="中文",
                text=text,
                text_language="中文",
                top_k=15, top_p=0.9, temperature=0.8,
                speed=float(speed or 1.0),
                if_sr=False,
                use_flash_attention=use_flash,
            ))
            if not result:
                raise RuntimeError("克隆 TTS 没有返回音频")
            sr, audio = result[-1]
            name = "voice_%s_%s.wav" % (vid, uuid.uuid4().hex[:10])
            out = os.path.join(OUT_DIR, name)
            sv["sf"].write(out, audio, sr)
            return out, name

    def synth(self, vid: str, text: str, speed: float = 1.0):
        v = self.voices.get(vid)
        if not v:
            raise RuntimeError("未知音色: %s" % vid)
        if v["type"] == "edge":
            return self._synth_edge(vid, text, speed)
        return self._synth_clone(vid, text, speed)


class Handler(BaseHTTPRequestHandler):
    service: VoiceService = None  # type: ignore[assignment]

    def log_message(self, fmt, *args):
        print("[voice] " + (fmt % args), flush=True)

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        length = int(self.headers.get("content-length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

    def do_GET(self):
        svc = self.service
        if self.path == "/health":
            self._send(200, {"ok": True, "selected": svc.selected, "loaded": svc.loaded})
        elif self.path == "/engines":
            engines = [{
                "id": k, "name": v["name"], "type": v["type"], "available": svc.available(k),
            } for k, v in svc.voices.items()]
            self._send(200, {"ok": True, "selected": svc.selected, "engines": engines})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        svc = self.service
        if self.path == "/select":
            try:
                pid = str(self._body().get("id") or "").strip()
                if pid not in svc.voices:
                    self._send(400, {"error": "未知音色"})
                    return
                svc.selected = pid
                svc.save_state()
                if svc.voices[pid]["type"] == "clone":
                    svc._load_clone(pid)   # 预热，失败不算切换失败（首次 /say 会重试）
                self._send(200, {"ok": True, "selected": pid, "name": svc.voices[pid]["name"]})
            except Exception as exc:
                traceback.print_exc()
                self._send(500, {"error": str(exc)})
            return
        if self.path == "/say":
            try:
                body = self._body()
                text = str(body.get("text") or "").strip()
                if not text:
                    self._send(400, {"error": "text required"})
                    return
                pid = str(body.get("id") or svc.selected).strip()
                path, name = svc.synth(pid, text, body.get("speed") or 1.0)
                self._send(200, {
                    "ok": True, "file": path, "name": name, "engine": pid,
                    "bytes": os.path.getsize(path),
                })
            except Exception as exc:
                traceback.print_exc()
                self._send(500, {"error": str(exc)})
            return
        self._send(404, {"error": "not found"})


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(CONFIG_FILE):
        raise SystemExit(
            "找不到音色配置：%s\n把 voices.example.json 复制为 voices.json 再按需修改（或用 VOICE_CONFIG 指定）。"
            % CONFIG_FILE
        )
    selected, voices = load_voices(CONFIG_FILE)
    svc = VoiceService(voices, selected)
    svc.restore_state()
    Handler.service = svc
    print("[voice] profiles=%s selected=%s" % (list(voices), svc.selected), flush=True)
    print("[voice] listening http://127.0.0.1:%d" % PORT, flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
