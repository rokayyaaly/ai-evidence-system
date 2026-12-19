from backend import app as app_module
from backend.ratelimit import RateLimiter, parse


def test_parse():
    assert parse("30/600") == (30, 600.0)
    assert parse("0") is None
    assert parse("junk") is None


def test_sliding_window():
    rl = RateLimiter("2/10")
    assert rl.check("a", now=0) is None
    assert rl.check("a", now=1) is None
    assert rl.check("a", now=2) == 8            # third request waits for the first to expire
    assert rl.check("b", now=2) is None         # other clients are unaffected
    assert rl.check("a", now=10.5) is None      # window moved on


def test_disabled_limiter_allows_everything():
    rl = RateLimiter("0")
    assert all(rl.check("a", now=i) is None for i in range(100))


def test_api_returns_429(client, photo_jpeg, monkeypatch):
    monkeypatch.setattr(app_module, "limiter", RateLimiter("1/600"))
    files = {"file": ("a.jpg", photo_jpeg, "image/jpeg")}
    headers = {"x-forwarded-for": "203.0.113.7, 10.0.0.1"}
    assert client.post("/api/analyze", files=files, headers=headers).status_code == 200
    r = client.post("/api/analyze", files=files, headers=headers)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) > 0
    assert "try again" in r.json()["detail"]
    other = client.post("/api/analyze", files=files, headers={"x-forwarded-for": "198.51.100.2"})
    assert other.status_code == 200
