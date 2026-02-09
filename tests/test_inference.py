from fastapi.testclient import TestClient
import sys
import os

# Add the project root to python path so we can import 'service'
sys.path.append("/content/drive/My Drive/cricket-inference-test")

from service.app import app

def test_health():
    client = TestClient(app)
    r = client.get('/healthz')
    assert r.status_code == 200

def test_infer():
    client = TestClient(app)
    # Note: We use a simple prompt. The model might be slow, so we just check 200 OK.
    r = client.post('/infer', json={'prompt': 'How many runs in last 5 overs?'})
    assert r.status_code == 200
    assert 'answer' in r.json()