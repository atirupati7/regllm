"""Real LiteLLM wiring over loopback; no model download or external network."""

import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from regllm.schema import read_records
from regllm.sources import LocalTextAdapter

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(importlib.util.find_spec("litellm") is None, reason="needs the llm extra")
@pytest.mark.parametrize("valid_json", [True, False], ids=["scenario-written", "invalid-json"])
def test_real_litellm_on_loopback(tmp_path, valid_json):
    provisions = list(LocalTextAdapter(ROOT / "docs/demos/fictional-rules").provisions())
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            prompt = body["messages"][0]["content"]
            provision = next(p for p in provisions if f"Provision {p.citation} (" in prompt)
            content = (
                json.dumps(
                    {
                        "question": "What must the firm do?",
                        "answer": f"{provision.citation}: {provision.text}",
                    }
                )
                if valid_json
                else '{"question": "What must the firm do?",}'
            )
            response = json.dumps(
                {
                    "id": "local-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "northmere-test",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    # The process below starts with fresh imports and applies its socket guard
    # before importing LiteLLM. The usual suite-wide guard stays on in this process.
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_port
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        env.update(
            OPENAI_API_BASE=f"http://127.0.0.1:{port}/v1",
            OPENAI_API_KEY="northmere-test-token",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
        )
        try:
            result = subprocess.run(
                [sys.executable, "-I", __file__, str(port), str(tmp_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert result.returncode == (0 if valid_json else 1), result.stdout + result.stderr
    assert len(requests) == len(provisions) == 3
    for path, auth, body in requests:
        assert path == "/v1/chat/completions"
        assert auth == "Bearer northmere-test-token"
        assert body["model"] == "northmere-test"
        assert body["temperature"] == 0.2
    records = read_records(tmp_path / "records.jsonl")
    scenarios = [r for r in records if r.task == "scenario"]
    assert len(scenarios) == (3 if valid_json else 0)
    assert all(r.generator == "llm:openai/northmere-test" for r in scenarios)
    assert sum(r.generator == "template" for r in records) == 18
    expected = (
        "model step: 3 asked, 3 kept, 0 dropped"
        if valid_json
        else "model step: 3 asked, 0 kept, 3 dropped (3 not_json)"
    )
    assert expected in result.stdout
    assert "outside network attempts: []" in result.stdout


def _install_socket_guard(port):
    attempted = []
    sendto = socket.socket.sendto
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    getaddrinfo = socket.getaddrinfo
    socketpair = socket.socketpair

    def check(address):
        if address != ("127.0.0.1", port):
            attempted.append(repr(address))
            raise AssertionError(f"outside network address: {address!r}")

    def guarded_connect(sock, address):
        check(address)
        return connect(sock, address)

    def guarded_connect_ex(sock, address):
        check(address)
        return connect_ex(sock, address)

    def guarded_sendto(sock, data, *args):
        check(args[-1])
        return sendto(sock, data, *args)

    def guarded_getaddrinfo(host, service, *args, **kwargs):
        check((host, service))
        return getaddrinfo(host, service, *args, **kwargs)

    def loopback_socketpair(family=None, type=socket.SOCK_STREAM, proto=0):
        # Windows asyncio uses socketpair() for wake-ups. Its stdlib fallback
        # calls socket.connect(), which the guard would reject. Keep this one
        # connection private to a freshly bound listener; never allow arbitrary
        # loopback destinations through the guarded socket methods.
        if family not in (None, socket.AF_INET) or type != socket.SOCK_STREAM or proto != 0:
            return socketpair(family, type, proto)
        with socket.socket(socket.AF_INET, type, proto) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            client = socket.socket(socket.AF_INET, type, proto)
            peer = None
            try:
                client.settimeout(5)
                connect(client, listener.getsockname())
                listener.settimeout(5)
                peer, _ = listener.accept()
                if (
                    peer.getsockname() != client.getpeername()
                    or client.getsockname() != peer.getpeername()
                ):
                    raise ConnectionError("unexpected socket-pair peer")
                client.settimeout(None)
                return peer, client
            except BaseException:
                client.close()
                if peer is not None:
                    peer.close()
                raise

    # Use the same TCP pair on every platform so Linux/macOS CI exercises the
    # Windows path, including event loops created lazily by LiteLLM.
    socket.socketpair = loopback_socketpair
    socket.socket.sendto = guarded_sendto
    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    socket.getaddrinfo = guarded_getaddrinfo
    return attempted


def _guarded_client(port, out):
    # Install before the first real LiteLLM import, including lazy imports.
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    assert "litellm" not in sys.modules
    attempted = _install_socket_guard(port)
    from regllm.cli import main

    status = main(
        [
            "build",
            "--offline",
            str(ROOT / "docs/demos/fictional-rules"),
            "--llm-model",
            "openai/northmere-test",
            "-o",
            out,
        ]
    )
    print(f"outside network attempts: {attempted}")
    assert not attempted
    return status


@pytest.mark.parametrize(
    "address", [("127.0.0.1", 1), ("::1", 1), ("192.0.2.1", 443), ("example.org", 443)]
)
def test_socket_guard_and_wakeup_pair(address):
    result = subprocess.run(
        [sys.executable, "-I", __file__, "check-guard", json.dumps(address)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_guard(address):
    assert "litellm" not in sys.modules
    attempted = _install_socket_guard(0)
    # Real sockets exercise the Windows TCP fallback even on POSIX CI.
    reader, writer = socket.socketpair()
    with reader, writer:
        writer.sendall(b"wake up")
        assert reader.recv(7) == b"wake up"
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        loop.call_soon_threadsafe(loop.stop)
        loop.run_forever()
    finally:
        loop.close()
    assert not attempted
    with socket.socket() as sock:
        for operation in (
            lambda: sock.connect(address),
            lambda: sock.connect_ex(address),
            lambda: sock.sendto(b"blocked", address),
            lambda: socket.getaddrinfo(*address),
        ):
            with pytest.raises(AssertionError, match="outside network address"):
                operation()
    assert len(attempted) == 4
    assert "litellm" not in sys.modules


if __name__ == "__main__":
    if sys.argv[1] == "check-guard":
        _check_guard(tuple(json.loads(sys.argv[2])))
    else:
        raise SystemExit(_guarded_client(int(sys.argv[1]), sys.argv[2]))
