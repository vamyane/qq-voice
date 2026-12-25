# -*- coding: utf-8 -*-
"""冒烟测试：对运行中的 TTS 服务打几条请求，检查返回字段与生成的文件。

用法：
    python smoke_test.py                 # 默认测 http://127.0.0.1:11437
    TTS_URL=http://127.0.0.1:11437 python smoke_test.py
"""
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("TTS_URL", "http://127.0.0.1:11437").rstrip("/")

CASES = [
    ("默认音色", {"text": "收到啦，我这就去看看", "rate": 175}),
    ("语速偏快", {"text": "好呀好呀，马上就来", "rate": 210}),
    ("换男声", {"text": "别急，慢慢说，我在听", "rate": 175, "voice": "yunxi"}),
    ("长句", {"text": "今天天气挺好的，你要是没啥事就出来走走吧，别老闷在家里", "rate": 175}),
]


def post(path, payload, timeout=60):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
        health = json.loads(r.read().decode("utf-8"))
    print("health:", json.dumps(health, ensure_ascii=False))

    failed = 0
    for label, payload in CASES:
        t0 = time.time()
        try:
            d = post("/say", payload)
            ok = bool(d.get("ok")) and os.path.exists(d.get("file", "")) and d.get("bytes", 0) > 500
            print("[%s] %-6s %.2fs engine=%s voice=%s bytes=%s name=%s" % (
                "OK" if ok else "!!", label, time.time() - t0,
                d.get("engine"), d.get("voice"), d.get("bytes"), d.get("name"),
            ))
            if not ok:
                failed += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("[!!] %-6s %s" % (label, e))
    print("failed:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
