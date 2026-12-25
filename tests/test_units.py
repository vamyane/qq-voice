# -*- coding: utf-8 -*-
"""纯函数单测（不联网、不装重依赖）：python -m unittest discover -s tests"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestTtsHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("TTS_OUT_DIR", tempfile.mkdtemp(prefix="tts_out_"))
        import tts_server
        cls.tts = tts_server

    def test_rate_to_pct_uses_sapi_175_baseline(self):
        f = self.tts.rate_to_pct
        self.assertEqual(f(175), "+0%")
        self.assertEqual(f(210), "+20%")
        self.assertEqual(f(140), "-20%")
        self.assertEqual(f(350), "+100%")   # 210/175 - 1 = +100%
        self.assertEqual(f(10), "-50%")     # clamp low
        self.assertEqual(f(9999), "+100%")  # clamp high

    def test_rate_to_pct_tolerates_garbage(self):
        self.assertEqual(self.tts.rate_to_pct(None), "+0%")
        self.assertEqual(self.tts.rate_to_pct("abc"), "+0%")

    def test_known_voices_map_to_neural_names(self):
        for alias, full in self.tts.VOICES.items():
            self.assertTrue(full.endswith("Neural"), alias)
        self.assertIn("xiaoxiao", self.tts.VOICES)
        self.assertEqual(self.tts.DEFAULT_VOICE, "xiaoxiao")


class TestVoiceConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("VOICE_OUT_DIR", tempfile.mkdtemp(prefix="voice_out_"))
        import voice_server
        cls.vs = voice_server

    def test_edge_and_clone_profiles_normalize(self):
        res = self.vs.normalize_voices({
            "voices": [
                {"id": "e1", "name": "晓晓", "type": "edge", "voice": "zh-CN-XiaoxiaoNeural"},
                {"id": "c1", "name": "克隆", "type": "clone",
                 "gpt": "w/a.ckpt", "sovits": "w/a.pth", "ref": "r/ref.wav", "ref_text": "你好"},
            ]
        }, "/base")
        selected, voices = res
        self.assertEqual(selected, "e1")  # 未指定 selected → 取第一个
        self.assertEqual(set(voices), {"e1", "c1"})
        self.assertEqual(voices["e1"]["type"], "edge")
        self.assertEqual(voices["c1"]["gpt"], os.path.normpath("/base/w/a.ckpt"))
        self.assertEqual(voices["c1"]["ref"], os.path.normpath("/base/r/ref.wav"))
        self.assertEqual(voices["c1"]["ref_text"], "你好")

    def test_absolute_paths_are_kept(self):
        abs_gpt = os.path.abspath("/abs/gpt.ckpt")
        _, voices = self.vs.normalize_voices({"voices": [
            {"id": "c", "type": "clone", "gpt": abs_gpt, "sovits": "s.pth", "ref": "r.wav"},
        ]}, "/base")
        self.assertEqual(voices["c"]["gpt"], abs_gpt)
        self.assertEqual(voices["c"]["ref_text"], "")  # ref_text 可省略

    def test_invalid_configs_raise(self):
        bad = [
            None,
            {},
            {"voices": []},
            {"voices": [{"id": "a", "type": "edge"}]},                          # 缺 voice
            {"voices": [{"id": "a", "type": "clone", "gpt": "g", "ref": "r"}]},  # 缺 sovits
            {"voices": [{"id": "a", "type": "nope"}]},                          # 未知 type
            {"voices": [{"id": "a", "type": "edge", "voice": "v"}, {"id": "a", "type": "edge", "voice": "v2"}]},  # 重复 id
        ]
        for cfg in bad:
            with self.assertRaises(ValueError, msg=str(cfg)):
                self.vs.normalize_voices(cfg, "/base")

    def test_selected_falls_back_when_unknown(self):
        selected, _ = self.vs.normalize_voices(
            {"selected": "ghost", "voices": [{"id": "e1", "type": "edge", "voice": "v"}]}, "/base")
        self.assertEqual(selected, "e1")

    def test_example_config_in_repo_is_valid(self):
        with open(os.path.join(ROOT, "voices.example.json"), encoding="utf-8") as f:
            data = json.load(f)
        selected, voices = self.vs.normalize_voices(data, ROOT)
        self.assertTrue(selected in voices)
        self.assertTrue(any(v["type"] == "clone" for v in voices.values()))

    def test_availability_checks_clone_files(self):
        tmp = tempfile.mkdtemp(prefix="voice_avail_")
        _, voices = self.vs.normalize_voices({"voices": [
            {"id": "e", "type": "edge", "voice": "v"},
            {"id": "c", "type": "clone", "gpt": os.path.join(tmp, "g.ckpt"),
             "sovits": os.path.join(tmp, "s.pth"), "ref": os.path.join(tmp, "r.wav")},
        ]}, tmp)
        svc = self.vs.VoiceService(voices, "e")
        self.assertTrue(svc.available("e"))
        self.assertFalse(svc.available("c"))
        for fn in ("g.ckpt", "s.pth", "r.wav"):
            open(os.path.join(tmp, fn), "w").close()
        self.assertTrue(svc.available("c"))

    def test_restore_state_prefers_saved_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "voices.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump({"selected": "e1", "voices": [
                    {"id": "e1", "type": "edge", "voice": "v"},
                    {"id": "e2", "type": "edge", "voice": "v2"},
                ]}, f)
            selected, voices = self.vs.load_voices(cfg_path)
            svc = self.vs.VoiceService(voices, selected)
            state = cfg_path + ".state.json"
            with open(state, "w", encoding="utf-8") as f:
                json.dump({"selected": "e2"}, f)
            old_state = self.vs.STATE_FILE
            self.vs.STATE_FILE = state
            try:
                self.assertEqual(svc.restore_state(), "e2")
                svc.selected = "e1"
                svc.save_state()
                with open(state, encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["selected"], "e1")
            finally:
                self.vs.STATE_FILE = old_state


class TestAsrHelpers(unittest.TestCase):
    def test_clean_strips_funasr_tags(self):
        os.environ.setdefault("ASR_PORT", "11436")
        import asr_server
        self.assertEqual(asr_server.clean("<|zh|><|NEUTRAL|><|Speech|> 你好，世界 "), "你好，世界")
        self.assertEqual(asr_server.clean(""), "")
        self.assertEqual(asr_server.clean(None), "")


if __name__ == "__main__":
    unittest.main()
