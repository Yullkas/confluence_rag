import json
import logging

from scripts.load_test import Timings, summary


def test_report_counts_rejections_separately_and_times_successful_responses():
    rows = [
        {"status": 200, "http_ms": 1500, "queue_wait_ms": 0, "sources": 1},
        {"status": 200, "http_ms": 4000, "queue_wait_ms": 2000, "sources": 0},
        {"status": 503, "http_ms": 2, "error": "queue_full"},
        {"status": 0, "http_ms": 8000, "error": "client_timeout"},
    ]
    report = summary(rows, 10)
    assert report["n"] == 4 and report["ok"] == 2 and report["with_sources"] == 1
    assert report["ok_rps"] == 0.2
    assert report["p50_ms"] == 1500 and report["p95_ms"] == 4000
    assert report["queue_p95_ms"] == 2000
    assert report["errors"] == {"queue_full": 1, "client_timeout": 1}
    assert summary(rows[2:], 1)["p95_ms"] is None


def test_timing_collector_separates_requests_and_skips_text():
    collector = Timings()
    for event, request_id, fields in [
        ("model_slot_acquired", "a", {"wait_ms": 2}),
        ("model_slot_acquired", "b", {"wait_ms": 4}),
        ("model_slot_acquired", "a", {"wait_ms": 3}),
        ("generation_completion", "a", {"completion_tokens": 25}),
        ("chat_completed", "a", {"question": "private", "queue_wait_ms": 50}),
    ]:
        message = json.dumps(dict(event=event, request_id=request_id, **fields))
        collector.emit(logging.makeLogRecord({"name": "app.test", "msg": message}))
    assert collector.data["a"] == {"slot_wait_ms": 5, "output_tokens": 25, "queue_wait_ms": 50}
    assert collector.data["b"] == {"slot_wait_ms": 4}
