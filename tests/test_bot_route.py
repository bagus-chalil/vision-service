"""POST /api/insights/route with Ollama mocked (run: LOAD_PADDLEOCR=0 python tests/test_bot_route.py)."""
import os
import sys

os.environ["LOAD_PADDLEOCR"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import llm_extract  # noqa: E402
import main  # noqa: E402

client = TestClient(main.app)
URL = "/api/insights/route"
INTENTS = [
    {"name": "trials_by_status", "description": "daftar trial per status", "params": ["status", "product_type"]},
    {"name": "stuck_trials", "description": "trial yang macet", "params": ["days"]},
    {"name": "trial_status", "description": "status satu trial", "params": ["trial_code"]},
]
BODY = {"question": "berapa trial tube yang lagi nunggu approval?", "intents": INTENTS, "product_types": ["Tube", "Bottle"]}

# happy path: closed list honoured, params filtered/canonicalised
llm_extract.chat_text = lambda s, p: '```json\n{"intent":"trials_by_status","params":{"status":"ready for approval","product_type":"tube","junk":"x"},"confidence":0.9}\n```'
r = client.post(URL, json=BODY)
assert r.status_code == 200, r.text
assert r.json() == {"status": "OK", "intent": "trials_by_status", "params": {"status": "Ready for Approval", "product_type": "Tube"}, "confidence": 0.9}, r.text

# the prompt carries the closed list and the question, nothing else is sent by the consumer
seen = {}
llm_extract.chat_text = lambda s, p: seen.update(system=s, prompt=p) or '{"intent":"none","params":{},"confidence":0}'
client.post(URL, json=BODY)
assert "- stuck_trials:" in seen["prompt"] and "Tube, Bottle" in seen["prompt"] and "berapa trial tube" in seen["prompt"]
assert "TIDAK menjawab" in seen["system"]

# misses are 200 with intent null: none, unknown intent, bad json, param not declared by the intent
for raw in [
    '{"intent":"none","params":{},"confidence":0}',
    '{"intent":"delete_everything","params":{},"confidence":1}',
    "maaf saya tidak tahu",
    '{"intent":',
    "[1,2]",
]:
    llm_extract.chat_text = lambda s, p, raw=raw: raw
    j = client.post(URL, json=BODY).json()
    assert j["intent"] is None and j["params"] == {}, (raw, j)

llm_extract.chat_text = lambda s, p: '{"intent":"stuck_trials","params":{"days":"14","status":"Draft","trial_code":"x"},"confidence":5}'
j = client.post(URL, json=BODY).json()
assert j["intent"] == "stuck_trials" and j["params"] == {"days": 14} and j["confidence"] == 1.0, j

# unknown product type is dropped, not trusted
llm_extract.chat_text = lambda s, p: '{"intent":"trials_by_status","params":{"product_type":"Rocket"},"confidence":0.8}'
assert client.post(URL, json=BODY).json()["params"] == {}

# bad requests
assert client.post(URL, json={**BODY, "question": "  "}).status_code == 400
assert client.post(URL, json={**BODY, "question": "x" * 501}).status_code == 400
assert client.post(URL, json={**BODY, "intents": []}).status_code == 400
assert client.post(URL, json={**BODY, "intents": [{"name": "Bad Name!"}]}).status_code == 400
assert client.post(URL, json={"question": "q"}).status_code == 422

# Ollama down / empty answer
def boom(s, p):
    raise llm_extract.LlmUnavailable("down")
llm_extract.chat_text = boom
assert client.post(URL, json=BODY).status_code == 503
llm_extract.chat_text = lambda s, p: "  "
assert client.post(URL, json=BODY).status_code == 503

print("bot route OK")
