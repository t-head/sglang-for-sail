"""CPU-only TCP control for the explicit offline Decode benchmark."""

from __future__ import annotations

import hashlib
import json
import re
import select
import socket
import socketserver
import threading
import time
from urllib.parse import urlsplit

MAX_FRAME = 1 << 20
NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")


def address(value):
    parsed = urlsplit("//" + value)
    if not parsed.hostname or parsed.port is None or not 0 < parsed.port < 65536:
        raise ValueError("Expected an explicit benchmark control host:port")
    return parsed.hostname, parsed.port


def config_digest(config):
    # Local output locations need not be identical across nodes.
    workload = {
        key: value
        for key, value in config.items()
        if key not in ("run_dir", "trace_dir")
    }
    return hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()


def frame(value):
    data = json.dumps(value, separators=(",", ":")).encode() + b"\n"
    if len(data) > MAX_FRAME:
        raise ValueError("Benchmark control frame is too large")
    return data


def poke(sock):
    try:
        sock.send(b"\0")
    except (BlockingIOError, OSError):
        pass


def receive(sock, buffer):
    data = sock.recv(65536)
    if not data:
        raise ConnectionError("Benchmark control peer disconnected")
    buffer += data
    messages = []
    while b"\n" in buffer:
        line, buffer = buffer.split(b"\n", 1)
        if len(line) > MAX_FRAME:
            raise ValueError("Benchmark control frame is too large")
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("Expected a benchmark control object")
        messages.append(item)
    if len(buffer) > MAX_FRAME:
        raise ValueError("Benchmark control frame is too large")
    return messages, buffer


class ControlServer:
    def __init__(self, endpoint, session, config, ranks, nodes):
        self.session = session
        self.digest = config_digest(config)
        self.ranks, self.nodes = ranks, nodes
        self.condition = threading.Condition()
        self.events = {}
        self.commands = []
        self.command_values = {}
        self.peers = {}
        self.failure = None
        self.stopping = threading.Event()
        host, port = address(endpoint)
        owner = self

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            block_on_close = False
            request_queue_size = 256
            address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                owner.handle(self.request)

        self.server = Server((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopping.set()
        with self.condition:
            peers = list(self.peers.values())
        for peer, wake in peers:
            poke(wake)
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def fail(self, message):
        with self.condition:
            self.failure = message
            self.condition.notify_all()
            for _, wake in self.peers.values():
                poke(wake)

    def publish(self, stage, name, value=True):
        if not NAME.fullmatch(stage) or not NAME.fullmatch(name):
            raise ValueError("Invalid benchmark command name")
        with self.condition:
            key = stage, name
            if key in self.command_values:
                if self.command_values[key] != value:
                    raise ValueError("Conflicting benchmark command")
                return
            self.command_values[key] = value
            self.commands.append([stage, name, value])
            self.condition.notify_all()
            for _, wake in self.peers.values():
                poke(wake)

    def wait_events(self, stage, phase, *, seconds, role="rank", count=None):
        count = count if count is not None else self.ranks
        deadline = time.monotonic() + seconds
        with self.condition:
            while True:
                if self.failure:
                    raise RuntimeError(self.failure)
                keys = [(role, i, stage, phase) for i in range(count)]
                if all(key in self.events for key in keys):
                    return [self.events[key] for key in keys]
                left = deadline - time.monotonic()
                if left <= 0:
                    missing = [
                        i for i, key in enumerate(keys) if key not in self.events
                    ]
                    raise TimeoutError(f"Missing benchmark {phase} peers: {missing}")
                self.condition.wait(left)

    def handle(self, sock):
        identity = None
        buffer, revision = b"", 0
        sock.settimeout(1)
        wake_read, wake_write = socket.socketpair()
        wake_write.setblocking(False)
        try:
            while not self.stopping.is_set():
                with self.condition:
                    failure = self.failure
                    changes = self.commands[revision:] if identity is not None else []
                    revision = len(self.commands) if identity is not None else 0
                if failure:
                    sock.sendall(frame({"type": "error", "message": failure}))
                    return
                if changes:
                    sock.sendall(frame({"type": "commands", "items": changes}))
                readable = select.select([sock, wake_read], [], [], 1)[0]
                if wake_read in readable:
                    wake_read.recv(65536)
                if sock not in readable:
                    continue
                messages, buffer = receive(sock, buffer)
                for message in messages:
                    if identity is None:
                        role, peer_id = message.get("role"), message.get("id")
                        limit = (
                            self.ranks
                            if role == "rank"
                            else self.nodes
                            if role == "node"
                            else 0
                        )
                        if (
                            message.get("type") != "hello"
                            or message.get("session") != self.session
                            or message.get("digest") != self.digest
                            or type(peer_id) is not int
                            or not 0 <= peer_id < limit
                        ):
                            raise ValueError("Invalid benchmark control handshake")
                        identity = role, peer_id
                        with self.condition:
                            if identity in self.peers:
                                raise ValueError("Duplicate live benchmark peer")
                            self.peers[identity] = sock, wake_write
                        sock.sendall(frame({"type": "welcome"}))
                        continue
                    stage, phase, data = (
                        message.get("stage"),
                        message.get("phase"),
                        message.get("data"),
                    )
                    if (
                        message.get("type") != "event"
                        or not isinstance(stage, str)
                        or not isinstance(phase, str)
                        or not NAME.fullmatch(stage)
                        or not NAME.fullmatch(phase)
                        or not isinstance(data, dict)
                        or (identity[0] == "rank" and data.get("rank") != identity[1])
                    ):
                        raise ValueError("Invalid benchmark event")
                    key = *identity, stage, phase
                    with self.condition:
                        if key in self.events and self.events[key] != data:
                            self.fail("Conflicting replay of a benchmark event")
                            raise ValueError(self.failure)
                        self.events[key] = data
                        self.condition.notify_all()
                        if phase == "failed":
                            self.fail("A benchmark peer failed; see its node log")
                    sock.sendall(frame({"type": "ack", "key": [stage, phase]}))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            try:
                sock.sendall(frame({"type": "error", "message": str(exc)}))
            except OSError:
                pass
        finally:
            with self.condition:
                if (
                    identity is not None
                    and self.peers.get(identity, (None,))[0] is sock
                ):
                    del self.peers[identity]
            wake_read.close()
            wake_write.close()


class ControlClient:
    """All network I/O runs outside the Scheduler's measured thread."""

    def __init__(self, endpoint, session, config, role, peer_id, *, seconds=60):
        self.endpoint = address(endpoint)
        self.hello = {
            "type": "hello",
            "session": session,
            "digest": config_digest(config),
            "role": role,
            "id": peer_id,
        }
        self.seconds = seconds
        self.condition = threading.Condition()
        self.pending, self.emitted, self.commands = {}, {}, {}
        self.error = None
        self.connected = False
        self.stopping = threading.Event()
        self.sock = None
        self.wake_read, self.wake_write = socket.socketpair()
        self.wake_write.setblocking(False)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _check(self):
        if self.error:
            raise RuntimeError(self.error)

    def emit(self, stage, phase, data):
        key = stage, phase
        with self.condition:
            self._check()
            if key in self.emitted:
                if self.emitted[key] != data:
                    raise ValueError("A benchmark event changed after publication")
                return
            self.emitted[key] = data
            self.pending[key] = {
                "type": "event",
                "stage": stage,
                "phase": phase,
                "data": data,
            }
            self.condition.notify_all()
        poke(self.wake_write)

    def has_emitted(self, stage, phase):
        with self.condition:
            self._check()
            return (stage, phase) in self.emitted

    def command(self, stage, name):
        with self.condition:
            self._check()
            return self.commands.get((stage, name))

    def wait_command(self, stage, name, *, seconds):
        deadline = time.monotonic() + seconds
        with self.condition:
            while (stage, name) not in self.commands:
                self._check()
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"Missing benchmark command {stage}/{name}")
                self.condition.wait(left)
            return self.commands[stage, name]

    def flush(self, *, seconds=5):
        deadline = time.monotonic() + seconds
        with self.condition:
            while self.pending:
                self._check()
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("Benchmark events were not acknowledged")
                self.condition.wait(left)

    def close(self):
        self.stopping.set()
        poke(self.wake_write)
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.thread.join(2)
        self.wake_read.close()
        self.wake_write.close()

    def _run(self):
        deadline = time.monotonic() + self.seconds
        while not self.stopping.is_set():
            try:
                with socket.create_connection(self.endpoint, timeout=0.5) as sock:
                    self.sock = sock
                    sock.settimeout(1)
                    sock.sendall(frame(self.hello))
                    buffer, sent = b"", set()
                    welcomed = False
                    while not self.stopping.is_set():
                        if (
                            not welcomed
                            and deadline is not None
                            and time.monotonic() >= deadline
                        ):
                            raise TimeoutError("Benchmark control handshake timed out")
                        if welcomed:
                            with self.condition:
                                outgoing = [
                                    (key, value)
                                    for key, value in self.pending.items()
                                    if key not in sent
                                ]
                            for key, value in outgoing:
                                sock.sendall(frame(value))
                                sent.add(key)
                        readable = select.select([sock, self.wake_read], [], [], 1)[0]
                        if self.wake_read in readable:
                            self.wake_read.recv(65536)
                        if sock not in readable:
                            continue
                        messages, buffer = receive(sock, buffer)
                        for message in messages:
                            kind = message.get("type")
                            with self.condition:
                                if kind == "welcome":
                                    welcomed = self.connected = True
                                    deadline = None
                                elif kind == "commands":
                                    for stage, name, value in message["items"]:
                                        self.commands[stage, name] = value
                                elif kind == "ack":
                                    self.pending.pop(tuple(message["key"]), None)
                                elif kind == "error":
                                    self.error = message["message"]
                                else:
                                    self.error = "Unknown benchmark control reply"
                                self.condition.notify_all()
                                if self.error:
                                    return
            except (OSError, ValueError, TypeError, KeyError) as exc:
                if deadline is None:
                    deadline = time.monotonic() + self.seconds
                if time.monotonic() >= deadline and not self.stopping.is_set():
                    with self.condition:
                        self.error = f"Benchmark control connection failed: {exc}"
                        self.condition.notify_all()
                    return
                self.stopping.wait(0.05)
            finally:
                self.sock = None
