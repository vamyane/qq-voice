# qq-voice · 本地语音 HTTP 微服务三件套

给机器人 / 桌宠 / 自动化脚本用的三个**本机零框架 HTTP 服务**：说人话（TTS）、听话（ASR）、换声线（克隆 TTS 切换）。每个都是单文件 Python 标准库 `http.server`，只监听 `127.0.0.1`，JSON 进 JSON 出。

配套的 QQ ↔ Agent 桥接：[`vamyane/qq-bridge`](https://github.com/vamyane/qq-bridge)（桥只发文字，语音由这里的 `/say` 生成文件，再把文件名交回桥发送）。

`Python 3.9+` · 标准库 HTTP · 零框架

| 服务 | 文件 | 端口 | 作用 | 依赖 |
|---|---|---|---|---|
| 主 TTS | `tts_server.py` | 11437 | 文字 → 语音（edge-tts 微软神经音色，失败自动回退 Windows SAPI） | `edge-tts`，可选 `pyttsx3`（Windows） |
| ASR | `asr_server.py` | 11436 | 音频（base64）→ 文字（FunASR SenseVoiceSmall） | `funasr` |
| 多音色 / 克隆 | `voice_server.py` | 11438 | 按配置在 edge 音色与 GPT-SoVITS 克隆音色间切换 | `edge-tts`；克隆需完整的 GPT-SoVITS |

---

## 快速开始

```bash
pip install edge-tts

python tts_server.py          # http://127.0.0.1:11437
```

```bash
curl -s http://127.0.0.1:11437/health
curl -s -X POST http://127.0.0.1:11437/say \
  -H "content-type: application/json" \
  -d '{"text":"收到啦，我这就去看看","voice":"xiaoxiao","rate":175}'
# → {"ok":true,"file":"…/audio/tts_xxx.mp3","name":"tts_xxx.mp3","bytes":15984,"engine":"edge","voice":"zh-CN-XiaoxiaoNeural"}
```

返回的 `name`（文件名，不是路径）就是调用方要交给下游（如 QQ 语音消息接口）的字段；文件落在输出目录（默认 `./audio`，`TTS_OUT_DIR` 可改）。

自检：另开一个终端 `python smoke_test.py`（打 4 条不同参数并校验返回文件）。

## API

### `tts_server.py`（11437）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{ok, out, engine, voice, edge_tts, voices}` |
| GET | `/voices` | 8 个中文音色别名表（别名 → `zh-CN-…Neural`） |
| POST | `/say` | `{"text": "…", "rate": 175, "voice": "xiaoxiao", "engine": "edge", "volume": 100}` → `{ok, file, name, bytes, engine, voice}` |

- `rate` 沿用 SAPI 的 **175 wpm 基准**，内部换算成 edge 的百分比（210 → `+20%`，140 → `-20%`）。
- 音色别名：`xiaoxiao`（晓晓，默认）`xiaoyi`（晓伊）`yunxi`（云希）`yunjian`（云健）`yunyang`（云扬）`yunxia`（云夏）`xiaobei`（晓北·东北）`xiaoni`（晓妮·陕西）。
- `engine`: `edge`（只走 edge，失败即报错）/ `auto`（失败回退 SAPI）。默认 `edge`，配置见 `tts_config.json`（把 `tts_config.example.json` 复制改名即可，**改完即生效，不用重启**）。
- 也可把 `tts_config.json` 删掉，全走默认值。

### `asr_server.py`（11436）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{ok, loaded}` |
| POST | `/asr` | `{"audio_base64": "…", "suffix": ".wav", "language": "zh"}` → `{ok, text}` |

- 模型 `iic/SenseVoiceSmall` 首次启动自动下载；`ASR_MODEL` / `ASR_DEVICE`（`cpu`/`cuda`）可改。
- 输出已去掉 FunASR 的 `<|zh|><|NEUTRAL|>` 这类标签。

### `voice_server.py`（11438）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{ok, selected, loaded}` |
| GET | `/engines` | 音色列表（含 `type: edge/clone` 与 `available`） |
| POST | `/select` | `{"id": "edge-yunxi"}` → 切换默认音色并持久化 |
| POST | `/say` | `{"text": "…", "speed": 1.0, "id": "可选：临时指定音色"}` → 同 `/say` 结构 |

音色表在 `voices.json`（`VOICE_CONFIG` 可改路径），把 `voices.example.json` 复制改名即可：

```json
{
  "selected": "edge-xiaoxiao",
  "voices": [
    {"id": "edge-xiaoxiao", "name": "微软晓晓", "type": "edge", "voice": "zh-CN-XiaoxiaoNeural"},
    {"id": "my-clone", "name": "我的克隆", "type": "clone",
     "gpt": "GPT-SoVITS/GPT_weights/my.ckpt", "sovits": "GPT-SoVITS/SoVITS_weights/my.pth",
     "ref": "refs/ref.wav", "ref_text": "参考音频里说的那句话"}
  ]
}
```

- 路径相对 `voices.json` 所在目录解析。
- `/select` 的选择写进 `voices.json.state.json`（`VOICE_STATE` 可改），优先于 json 里的 `selected`。
- `clone` 音色**延迟加载**：只有真的合成 clone 音色才会 `import` GPT-SoVITS / torch 并切换权重；只用 edge 音色时不需要装 GPT-SoVITS。

#### 声音克隆（clone 音色准备）

需要一份可用的 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)（含 `torch`、`soundfile`），放在 `./GPT-SoVITS` 或 `GPT_SOVITS_DIR` 指向的位置，并准备好：

- 微调后的 `GPT_weights/*.ckpt`、`SoVITS_weights/*.pth`（没微调就写 GPT-SoVITS 自带的 `s1v3.ckpt` / `v2Pro/s2Gv2Pro.pth`）
- 一段参考音频 `ref` 及其文字 `ref_text`（5–20 秒清晰人声）

## 环境变量

| 变量 | 服务 | 默认 | 说明 |
|---|---|---|---|
| `TTS_PORT` / `TTS_OUT_DIR` / `TTS_CONFIG` / `TTS_VOICE` | tts_server | `11437` / `./audio` / `./tts_config.json` / `xiaoxiao` | 端口、输出目录、配置、默认音色 |
| `ASR_PORT` / `ASR_MODEL` / `ASR_DEVICE` | asr_server | `11436` / `iic/SenseVoiceSmall` / `cpu` | 端口、模型、设备 |
| `VOICE_PORT` / `VOICE_OUT_DIR` / `VOICE_CONFIG` / `VOICE_STATE` / `GPT_SOVITS_DIR` | voice_server | `11438` / `./audio` / `./voices.json` / `voices.json.state.json` / `./GPT-SoVITS` | 同上 |

## 目录

```
qq-voice/
├── tts_server.py            # 主 TTS（edge-tts + SAPI 回退）
├── asr_server.py            # ASR（FunASR SenseVoice）
├── voice_server.py          # 多音色 / GPT-SoVITS 克隆切换
├── tts_config.example.json  # tts_server 可选配置示例
├── voices.example.json      # voice_server 音色表示例
├── smoke_test.py            # 对运行中的 tts_server 打 4 条冒烟请求
├── tests/test_units.py      # 11 条纯函数单测（不联网）
└── requirements.txt
```

## 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| 返回 `engine: "sapi"` | edge 调不通（网络/接口更新） | 看服务日志 `[tts] edge 失败` |
| `WSServerHandshakeError 403` | edge-tts 版本旧，微软换了鉴权 | `pip install -U edge-tts` |
| `/say` 返回 `text required` | 请求体没带 `text` | 检查调用方 |
| 合成文件 0 字节 | 中途断开 | `engine: "auto"` 会自动回退 SAPI 重来一次 |
| `/engines` 里 clone 显示 `available: false` | `gpt`/`sovits`/`ref` 文件不存在 | 按「声音克隆」一节准备权重与参考音频 |

## 许可

[MIT](LICENSE)。参考音频与克隆音色请确保来自本人或已获明确授权的声音。
