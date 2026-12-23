import os
import httpx
import pytest
from api_client import GatewayClient, GatewayError, safe_error, settings

def fake_client(handler, model="mock-model"):
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return GatewayClient(api_key="unit-test-secret",base_url="https://api.zhangsan.shop/v1",
                         model=model,http_client=http_client,max_retries=0)

def test_sdk_routes_and_chat():
    paths = []
    def handler(request):
        paths.append(request.url.path)
        if request.url.path.endswith("/models"):
            return httpx.Response(200,json={"data":[{"id":"mock-model","object":"model","created":0,"owned_by":"test"}],"object":"list"})
        return httpx.Response(200,json={"id":"test","object":"chat.completion","created":0,"model":"mock-model",
             "choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]})
    client=fake_client(handler)
    try:
        report=client.test_connection()
        assert report["chat_ok"] and report["model_list_ok"]
        assert paths == ["/v1/models","/v1/chat/completions"]
        assert client.counts["chat_requests"] == 1
    finally: client.close()

@pytest.mark.parametrize("status", [401,403,404,429,500])
def test_sdk_error_sanitized(status):
    client=fake_client(lambda req:httpx.Response(status,json={"error":{"message":"unit-test-secret","type":"error"}}))
    try:
        with pytest.raises(GatewayError) as err:
            client.call_model("test")
        assert "unit-test-secret" not in str(err.value)
        assert str(status) in str(err.value)
    finally: client.close()

def test_nonstandard_success_error():
    client=fake_client(lambda req:httpx.Response(200,json={"success":False,"message":"unit-test-secret"}))
    try:
        with pytest.raises(GatewayError) as err:
            client.call_model("test")
        assert "unit-test-secret" not in str(err.value)
    finally: client.close()

def test_no_model_guess():
    client=fake_client(lambda req:httpx.Response(200,json={"data":[{"id":"available-model"}],"object":"list"}),model="")
    try:
        report=client.test_connection()
        assert not report["chat_ok"]
        assert client.counts["chat_requests"] == 0
    finally: client.close()

def test_model_list_unsupported_chat_allowed():
    def handler(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(404,json={"error":{"message":"unsupported"}})
        return httpx.Response(200,json={"id":"test","object":"chat.completion","created":0,"model":"mock-model",
            "choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]})
    client=fake_client(handler)
    try:
        report=client.test_connection()
        assert report["chat_ok"] and not report["model_list_ok"]
    finally: client.close()

@pytest.mark.live_api
def test_live_api_connection():
    if os.getenv("RSI_RUN_LIVE_API_TESTS") != "1":
        pytest.skip("Explicit opt-in RSI_RUN_LIVE_API_TESTS=1 required for paid external requests")
    from api_client import test_connection
    report=test_connection()
    assert report["chat_ok"], report["errors"]
