import json
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread

import pandas as pd
import pytest

from restaurant_forecast import demo


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch, HTTPServer(("127.0.0.1", 0), demo.Handler) as http:
        patch.setattr(demo, "OUT", tmp_path_factory.mktemp("http"))
        http.frames = {"2025-01-01": pd.DataFrame({
            "origin": "2025-01-01", "date": ["2025-01-02", "2025-01-03", "2025-01-04"],
            "h": [1, 2, 3], "dish": "STEAK", "forecast": 8.0,
        })}
        http.meta = {"model": "test"}
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield http
        finally:
            http.shutdown()
            thread.join()


def post(server, hosts, path="/preview", payload=None):
    client = HTTPConnection(*server.server_address, timeout=5)
    body = json.dumps(payload or {
        "origin": "2025-01-01", "changes": {"STEAK": 40}, "manual": {},
    }).encode()
    try:
        client.putrequest("POST", path, skip_host=True)
        for host in hosts:
            client.putheader("Host", host)
        client.putheader("Content-Type", "application/json")
        client.putheader("Content-Length", str(len(body)))
        client.endheaders(body)
        response = client.getresponse()
        return response.status, response.read()
    finally:
        client.close()


@pytest.mark.parametrize("name", ["localhost", "127.0.0.1"])
def test_local_preview_and_confirm(server, name):
    hosts = [f"{name}:{server.server_port}"]
    status, body = post(server, hosts)
    assert status == 200
    assert json.loads(body)["lines"][0]["lost_sales_g"] == 5000
    status, body = post(server, hosts, "/confirm")
    assert status == 200 and json.loads(body)["id"] > 0


def get(server, hosts):
    client = HTTPConnection(*server.server_address, timeout=5)
    try:
        client.putrequest("GET", "/", skip_host=True)
        for host in hosts:
            client.putheader("Host", host)
        client.endheaders()
        response = client.getresponse()
        response.read()
        return response.status
    finally:
        client.close()


def test_host_must_be_unique_local_and_match_port(server):
    port = server.server_port
    local = f"localhost:{port}"
    assert get(server, [local]) == 200
    for hosts in ([], [local, local], [f"localhost.example:{port}"],
                  [f"127.0.0.2:{port}"], ["localhost:0"], ["localhost"]):
        assert get(server, hosts) == 403
        assert post(server, hosts)[0] == 403
        assert post(server, hosts, "/confirm")[0] == 403


def test_unknown_policy_is_rejected(server):
    port = server.server_port
    payload = {"origin": "2025-01-01", "changes": {}, "manual": {}, "policy": "unknown"}
    assert post(server, [f"localhost:{port}"], payload=payload)[0] == 400
