"""OpenAI-compatible gateway only. Never record raw error bodies or credentials."""
from __future__ import annotations
import argparse
import json
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit
import httpx
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APIConnectionError, APITimeoutError
from common import ROOT, write_json, utc_now

DEFAULT_BASE_URL = "https://api.zhangsan.shop/v1"
PLACEHOLDERS = {"your-key", "your-api-key", "填写密钥", "在这里填写我的密钥"}
for name in ("httpx", "httpcore", "openai"):
    logging.getLogger(name).setLevel(logging.WARNING)

class GatewayError(RuntimeError):
    pass

def settings():
    load_dotenv(ROOT / ".env", override=False, encoding="utf-8-sig")
    return {"api_key": os.getenv("OPENAI_API_KEY", "").strip(),
            "base_url": os.getenv("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL,
            "model": os.getenv("OPENAI_MODEL", "").strip()}

def safe_error(exc):
    if isinstance(exc, APIStatusError):
        code = exc.status_code
        hints = {401: "Authentication failed. Check the local OPENAI_API_KEY.",
                 403: "Gateway denied permission. Check token or model access.",
                 404: "Route or model not found. Verify gateway documentation and base_url.",
                 429: "Rate limit or quota reached. Retries are bounded.",
                 500: "Gateway internal error. Retries are bounded.",
                 502: "Gateway upstream failure.", 503: "Gateway unavailable."}
        return f"HTTP {code}. " + hints.get(code, "Gateway returned an unsuccessful HTTP response.")
    if isinstance(exc, APITimeoutError):
        return "Gateway request timed out."
    if isinstance(exc, APIConnectionError):
        return "Gateway connection or TLS failed."
    if isinstance(exc, GatewayError):
        return str(exc)
    return "Unexpected gateway response (" + type(exc).__name__ + "). Raw response omitted for credential safety."

class GatewayClient:
    def __init__(self, api_key=None, base_url=None, model=None, http_client=None, max_retries=2):
        cfg = settings()
        self.api_key = cfg["api_key"] if api_key is None else api_key
        self.base_url = cfg["base_url"] if base_url is None else base_url
        self.model = cfg["model"] if model is None else model
        parts = urlsplit(self.base_url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise GatewayError("OPENAI_BASE_URL must be an HTTPS URL without embedded credentials, query or fragment.")
        if not self.api_key or self.api_key in PLACEHOLDERS:
            raise GatewayError("Missing OPENAI_API_KEY. Fill the local .env without sending the key in chat.")
        self.counts = {"http_requests": 0, "model_list_requests": 0, "chat_requests": 0, "chat_calls": 0}
        def count_request(request):
            self.counts["http_requests"] += 1
            if request.url.path.endswith("/models"):
                self.counts["model_list_requests"] += 1
            if request.url.path.endswith("/chat/completions"):
                self.counts["chat_requests"] += 1
        self.http_client = http_client or httpx.Client(timeout=httpx.Timeout(60., connect=15.), follow_redirects=False)
        self.http_client.event_hooks.setdefault("request", []).append(count_request)
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=60.,
                             max_retries=max_retries, http_client=self.http_client)

    def list_models(self):
        try:
            result = self.client.models.list()
            ids = [item.id for item in result.data if isinstance(item.id, str)]
            if not ids:
                raise GatewayError("Model listing returned no model IDs or a nonstandard error payload.")
            return ids
        except Exception as exc:
            raise GatewayError(safe_error(exc)) from None

    def call_model(self, prompt):
        if not self.model:
            raise GatewayError("Missing OPENAI_MODEL. Choose a model from the gateway model list.")
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        if not isinstance(messages, list):
            raise GatewayError("Reflection input must be a string or chat message list.")
        self.counts["chat_calls"] += 1
        try:
            reply = self.client.chat.completions.create(model=self.model, messages=messages, max_tokens=1600)
            content = reply.choices[0].message.content
            if not isinstance(content, str) or not content.strip():
                raise GatewayError("Chat Completions returned empty content or a nonstandard error payload.")
            # Defensive removal if a remote error response unexpectedly echoes a credential.
            return content.replace(self.api_key, "[REDACTED]")
        except Exception as exc:
            raise GatewayError(safe_error(exc)) from None

    def test_connection(self):
        report = {"timestamp_utc": utc_now(), "base_url": self.base_url, "model": self.model or None,
                  "models": [], "model_list_ok": False, "chat_ok": False, "errors": []}
        try:
            report["models"] = self.list_models()
            report["model_list_ok"] = True
        except GatewayError as exc:
            report["errors"].append(str(exc))
            # An unsupported listing route may still support Chat Completions with a user-specified model.
            if not self.model or any(code in str(exc) for code in ("401", "403")):
                report["request_counts"] = dict(self.counts)
                return report
        if not self.model:
            report["errors"].append("Select OPENAI_MODEL from the listed models. No default model was guessed.")
        else:
            try:
                self.call_model("Reply with the word OK.")
                report["chat_ok"] = True
            except GatewayError as exc:
                report["errors"].append(str(exc))
        report["request_counts"] = dict(self.counts)
        return report

    def close(self):
        self.client.close()

def test_connection():
    try:
        client = GatewayClient()
    except GatewayError as exc:
        return {"base_url": settings()["base_url"], "model": settings()["model"] or None,
                "model_list_ok": False, "chat_ok": False, "errors": [str(exc)], "timestamp_utc": utc_now()}
    try:
        return client.test_connection()
    finally:
        client.close()

def call_model(prompt):
    client = GatewayClient()
    try:
        return client.call_model(prompt)
    finally:
        client.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "metrics" / "api_connection.json")
    args = parser.parse_args()
    report = test_connection()
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    raise SystemExit(0 if report["chat_ok"] else 2)
