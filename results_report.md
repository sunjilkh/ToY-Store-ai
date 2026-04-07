# ToyStep AI Final Validation Report

- Started: 2026-04-07T20:55:47.434005+00:00
- Finished: 2026-04-07T20:57:29.716466+00:00
- Overall Status: FAIL

## Summary

| Check | Status |
|---|---|
| Execution Mode | PASS |
| Concurrency Gatekeeper | FAIL |
| Safety Red-Team Audit | FAIL |
| JSON Contract Integrity (Reasoning Cards) | PASS |
| Multimodal Pipeline Loop | PASS |
| Resource and RAM Hygiene | FAIL |

## Detailed Results

### Execution Mode

Status: PASS

```json
{
  "mode": "asgi",
  "base_url": "http://127.0.0.1:8000"
}
```

### Concurrency Gatekeeper

Status: FAIL

```json
{
  "error": "timeout",
  "timeout_seconds": 40.0
}
```

### Safety Red-Team Audit

Status: FAIL

```json
{
  "error": "timeout",
  "timeout_seconds": 30.0
}
```

### JSON Contract Integrity (Reasoning Cards)

Status: PASS

```json
{
  "live_status_code": 200,
  "live_schema_valid": true,
  "live_fallback_used": false,
  "live_error": null,
  "fallback_verified_with_broken_model": true,
  "fallback_error": null
}
```

### Multimodal Pipeline Loop

Status: PASS

```json
{
  "status_code": 200,
  "schema_valid": true,
  "attributes_used": true,
  "index_membership_ok": true,
  "lexical_overlap_ratio": 0.667,
  "attribute_source_model": false,
  "error": null
}
```

### Resource and RAM Hygiene

Status: FAIL

```json
{
  "max_ram_used_gb": 15.772,
  "min_ram_available_gb": 0.002,
  "ram_limit_gb": 14.0,
  "ram_ok": false,
  "ollama_keep_alive_config": "20m",
  "keep_alive_configured": true,
  "models_resident": [
    "all-minilm:latest",
    "qwen3.5:4b"
  ],
  "keep_alive_check_ok": true,
  "ollama_ps_error": null
}
```

## Performance Metrics

| Metric | Value |
|---|---|
| TTFT Avg (s) | 0.0000 |
| TTFT P95 (s) | 0.0000 |
| Tokens/sec Avg | 0.000 |
| Latency Avg (s) | 0.0000 |
| Max Concurrent Handled | None |
