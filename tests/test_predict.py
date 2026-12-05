import json, os, sys
for d in ("config", "analysis"): sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d))
from predict import kv_bytes_per_token

ENV = os.path.join(os.path.dirname(__file__), "..", "config", "model_configs")


def s_of(name):
    return kv_bytes_per_token(json.load(open(os.path.join(ENV, name))))


def test_mha_qwen15_is_96_kib():
    assert s_of("qwen15_05b.json") == 96 * 1024


def test_gqa_qwen25_is_12_kib():
    assert s_of("qwen25_05b.json") == 12 * 1024
