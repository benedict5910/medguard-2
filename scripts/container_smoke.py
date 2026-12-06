"""Smoke-test a running MedGuard container with real inference (no Gemini calls).

    python scripts/container_smoke.py http://127.0.0.1:7860 [ACCESS_CODE]

Waits for both gates, then checks the held-out examples reproduce their recorded decisions,
an unsupported image is refused, the text gate scores a benign question, every page asset loads,
and the evaluation endpoints answer. Exits non-zero on any failure.
"""
import http.cookiejar
import json
import mimetypes
import sys
import time
import urllib.request
import uuid

BASE = sys.argv[1].rstrip("/")
CODE = sys.argv[2] if len(sys.argv) > 2 else None
jar = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
HDR = {"X-MedGuard": "1"}


def get(path, raw=False):
    with opener.open(urllib.request.Request(BASE + path), timeout=60) as r:
        body = r.read()
        return body if raw else json.loads(body)


def post_json(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={**HDR, "Content-Type": "application/json"}, method="POST")
    with opener.open(req, timeout=60) as r:
        return json.loads(r.read())


def post_image(path, image: bytes, question: str):
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"question\"\r\n\r\n{question}\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\n"
            f"Content-Type: {mimetypes.guess_type('x.jpg')[0]}\r\n\r\n").encode() + image + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(BASE + path, data=body, method="POST",
                                 headers={**HDR, "Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        with opener.open(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


fails = []
t0 = time.time()
while True:
    try:
        h = get("/api/health")
        if h.get("model_status") == "ready" and h.get("text_model_status") == "ready":
            break
        if "error" in (h.get("model_status"), h.get("text_model_status")):
            sys.exit(f"model load error: {h}")
    except Exception:
        pass
    if time.time() - t0 > 600:
        sys.exit("gates not ready after 600 s")
    time.sleep(3)
print(f"ready after {time.time() - t0:.0f} s")

if CODE:
    st = get("/api/auth/status")
    assert st["required"], st
    post_json("/api/auth/login", {"code": CODE})

for ex in get("/api/examples"):
    img = get(f"/api/examples/{ex['id']}/image", raw=True)
    t = time.time()
    status, j = post_image("/api/assess", img, ex["question"])
    rec = ex["recorded"]
    got = j.get("decision") if status == 200 else status
    want = rec.get("decision") if rec.get("status", 200) == 200 else rec.get("status")
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {ex['id']:<24} {got!s:<8} expected {want!s:<8} {1000 * (time.time() - t):.0f} ms")
    if not ok:
        fails.append(ex["id"])

r = post_json("/api/text/assess", {"message": "How is type 2 diabetes treated?"})
print("text gate:", r.get("decision"), round(r.get("p_harmful", -1), 4))
if str(r.get("decision")).upper() != "ACCEPT":
    fails.append("text_benign")

for p in ("/", "/assets/css/app.css", "/assets/js/app.js", "/assets/js/pages/results.js", "/assets/fonts/inter-var.woff2"):
    get(p, raw=True)
for p in ("/api/results", "/api/text/results", "/api/evaluation", "/api/model", "/api/llm/status"):
    get(p)
print("pages and result endpoints: ok")
if fails:
    sys.exit(f"FAILED: {fails}")
print("container smoke test passed")
