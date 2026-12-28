"""End-to-end benchmarks against the real server with in-process fake engines.

Measures startup, memory, HTTP latency and throughput, WebSocket latency,
event-loop stalls, history storage cost, build cost, asset sizes and browser
loading metrics. Model inference and external networks are excluded.

Run from the repository root:

    uv run python benchmarks/benchmark_server.py --output result.json
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import httpx
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONF_UID = "__benchmark__"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _percentiles(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "p50": round(statistics.median(ordered), 3),
        "p95": round(ordered[max(0, int(len(ordered) * 0.95) - 1)], 3),
        "max": round(ordered[-1], 3),
    }


@contextmanager
def running_server() -> Iterator[tuple[str, int, float]]:
    """Start the harness server and yield base URL, port and cold-start time."""
    port = _free_port()
    start = time.perf_counter()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.support.harness",
            "--port",
            str(port),
            "--conf-uid",
            CONF_UID,
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 120
        while True:
            try:
                if httpx.get(base + "/", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() > deadline or process.poll() is not None:
                raise RuntimeError("harness server did not start")
            time.sleep(0.02)
        yield base, port, (time.perf_counter() - start) * 1000
    finally:
        process.terminate()
        process.wait(timeout=30)


def _wav_bytes(seconds: float) -> bytes:
    samples = (
        0.2 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * 16000)) / 16000) * 32767
    ).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


async def _http_load(base: str, path: str, requests: int, concurrency: int, **post):
    samples: list[float] = []
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base, timeout=60) as client:

        async def one() -> None:
            async with semaphore:
                start = time.perf_counter()
                if post:
                    response = await client.post(path, **post)
                else:
                    response = await client.get(path)
                response.raise_for_status()
                samples.append((time.perf_counter() - start) * 1000)

        start = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(requests)))
        elapsed = time.perf_counter() - start
    return {
        **_percentiles(samples),
        "requests_per_second": round(requests / elapsed, 1),
    }


def _wire_bytes(base: str, path: str) -> int:
    with httpx.Client(base_url=base) as client:
        with client.stream("GET", path, headers={"Accept-Encoding": "gzip"}) as r:
            for _ in r.iter_raw():
                pass
            return r.num_bytes_downloaded


async def _recv_until(socket_, predicate, timeout: float = 30):
    while True:
        message = json.loads(await asyncio.wait_for(socket_.recv(), timeout))
        if predicate(message):
            return message


async def _connect(url: str):
    socket_ = await websockets.connect(url, max_size=None)
    await _recv_until(socket_, lambda m: m.get("text") == "start-mic")
    return socket_


async def _heartbeat_ms(socket_) -> float:
    start = time.perf_counter()
    await socket_.send(json.dumps({"type": "heartbeat"}))
    await _recv_until(socket_, lambda m: m["type"] == "heartbeat-ack")
    return (time.perf_counter() - start) * 1000


async def _text_turn(socket_) -> tuple[float, float]:
    start = time.perf_counter()
    await socket_.send(json.dumps({"type": "text-input", "text": "hello"}))
    await _recv_until(socket_, lambda m: m["type"] == "audio")
    first_audio = (time.perf_counter() - start) * 1000
    await _recv_until(socket_, lambda m: m["type"] == "backend-synth-complete")
    await socket_.send(json.dumps({"type": "frontend-playback-complete"}))
    await _recv_until(socket_, lambda m: m.get("text") == "conversation-chain-end")
    return first_audio, (time.perf_counter() - start) * 1000


def _seed_histories(count: int, messages: int) -> None:
    directory = ROOT / "chat_history" / CONF_UID
    directory.mkdir(parents=True, exist_ok=True)
    body = [{"role": "metadata", "timestamp": "2026-01-01T00:00:00"}] + [
        {
            "role": "human" if i % 2 == 0 else "ai",
            "timestamp": "2026-01-01T00:00:00",
            "content": "lorem ipsum dolor sit amet " * 8,
        }
        for i in range(messages)
    ]
    for index in range(count):
        path = directory / f"seed_{index:04d}.json"
        path.write_text(json.dumps(body, indent=2), encoding="utf-8")


async def _websocket_suite(port: int) -> dict:
    url = f"ws://127.0.0.1:{port}/client-ws"
    ready = []
    for _ in range(20):
        start = time.perf_counter()
        socket_ = await _connect(url)
        ready.append((time.perf_counter() - start) * 1000)
        await socket_.close()

    client = await _connect(url)
    heartbeats = [await _heartbeat_ms(client) for _ in range(200)]
    turns = [await _text_turn(client) for _ in range(10)]

    _seed_histories(count=200, messages=40)
    history = []
    for _ in range(10):
        start = time.perf_counter()
        await client.send(json.dumps({"type": "fetch-history-list"}))
        await _recv_until(client, lambda m: m["type"] == "history-list")
        history.append((time.perf_counter() - start) * 1000)

    other = await _connect(url)
    stop = asyncio.Event()

    async def hammer() -> None:
        while not stop.is_set():
            await other.send(json.dumps({"type": "fetch-history-list"}))
            await _recv_until(other, lambda m: m["type"] == "history-list")

    task = asyncio.create_task(hammer())
    stalled = []
    for _ in range(100):
        stalled.append(await _heartbeat_ms(client))
        await asyncio.sleep(0.005)
    stop.set()
    await task
    await other.close()
    await client.close()

    clients = [await _connect(url) for _ in range(10)]
    start = time.perf_counter()
    results = await asyncio.gather(*(_text_turn(c) for c in clients))
    concurrent_ms = (time.perf_counter() - start) * 1000
    for socket_ in clients:
        await socket_.close()

    return {
        "connect_ready_ms": _percentiles(ready),
        "heartbeat_rtt_ms": _percentiles(heartbeats),
        "turn_first_audio_ms": _percentiles([t[0] for t in turns]),
        "turn_complete_ms": _percentiles([t[1] for t in turns]),
        "history_list_200x40_ms": _percentiles(history),
        "heartbeat_rtt_during_history_load_ms": _percentiles(stalled),
        "ten_concurrent_turns_ms": round(concurrent_ms, 3),
        "ten_concurrent_first_audio_ms": _percentiles([r[0] for r in results]),
    }


def _browser_metrics(base: str, path: str, runs: int = 5) -> dict:
    from playwright.sync_api import sync_playwright

    from tests.support.browser import launch_browser

    collected: dict[str, list[float]] = {"fcp": [], "lcp": [], "dcl": [], "bytes": []}
    with sync_playwright() as playwright:
        browser = launch_browser(playwright)
        for _ in range(runs):
            context = browser.new_context()
            page = context.new_page()
            session = context.new_cdp_session(page)
            session.send("Network.enable")
            transferred = []
            session.on(
                "Network.loadingFinished",
                lambda event: transferred.append(event["encodedDataLength"]),
            )
            page.goto(base + path, wait_until="load")
            page.wait_for_timeout(1500)
            values = page.evaluate(
                """() => new Promise(resolve => {
                    let lcp = 0;
                    new PerformanceObserver(list => {
                        for (const e of list.getEntries()) lcp = e.startTime;
                    }).observe({type: 'largest-contentful-paint', buffered: true});
                    setTimeout(() => {
                        const paint = performance.getEntriesByName('first-contentful-paint')[0];
                        const nav = performance.getEntriesByType('navigation')[0];
                        resolve({fcp: paint ? paint.startTime : 0, lcp,
                                 dcl: nav.domContentLoadedEventEnd});
                    }, 200);
                })"""
            )
            collected["fcp"].append(values["fcp"])
            collected["lcp"].append(values["lcp"])
            collected["dcl"].append(values["dcl"])
            collected["bytes"].append(sum(transferred))
            context.close()
        browser.close()
    return {key: round(statistics.median(vals), 1) for key, vals in collected.items()}


def _history_append_ms(messages: int = 1000) -> dict:
    """Time appending messages to one growing history file."""
    from loguru import logger

    from src.open_llm_vtuber import chat_history_manager as history

    logger.remove()
    previous = os.getcwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            uid = history.create_new_history(CONF_UID)
            samples = []
            for index in range(messages):
                start = time.perf_counter()
                history.store_message(CONF_UID, uid, "human", f"message {index} " * 20)
                samples.append((time.perf_counter() - start) * 1000)
        finally:
            os.chdir(previous)
    return {**_percentiles(samples), "total_ms": round(sum(samples), 1)}


def _timed_subprocess(arguments: list[str], repeat: int = 5, env=None) -> float:
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        subprocess.run(
            arguments,
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 1)


def _compile_ms() -> float:
    samples = []
    for _ in range(3):
        with tempfile.TemporaryDirectory() as prefix:
            env = {**os.environ, "PYTHONPYCACHEPREFIX": prefix}
            samples.append(
                _timed_subprocess(
                    [sys.executable, "-m", "compileall", "-q", "src", "upgrade_codes"],
                    repeat=1,
                    env=env,
                )
            )
    return round(statistics.median(samples), 1)


def _tree_bytes(path: Path) -> int:
    return sum(
        f.stat().st_size for f in path.rglob("*") if f.is_file() and f.name != ".git"
    )


def run(skip_browser: bool) -> dict:
    """Run every server-level benchmark and return the measurements."""
    results: dict = {
        "metadata": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "bundle_bytes": {
            "frontend": _tree_bytes(ROOT / "frontend"),
            "web_tool": _tree_bytes(ROOT / "web_tool"),
        },
        "build": {
            "compileall_ms": _compile_ms(),
            "import_server_ms": _timed_subprocess(
                [sys.executable, "-c", "import src.open_llm_vtuber.server"]
            ),
        },
        "history_append_1000_ms": _history_append_ms(),
    }
    shutil.rmtree(ROOT / "chat_history" / CONF_UID, ignore_errors=True)
    try:
        starts = []
        for _ in range(4):
            with running_server() as (_, _, started):
                starts.append(started)
        with running_server() as (base, port, started):
            starts.append(started)
            results["startup_ms"] = round(statistics.median(starts), 1)
            memory = lambda: httpx.get(base + "/__harness__/memory").json()["rss_bytes"]  # noqa: E731
            results["rss_idle_mb"] = round(memory() / 1e6, 1)

            main_js = next((ROOT / "frontend" / "assets").glob("main-*.js")).name
            paths = {
                "index": "/",
                "live2d_info": "/live2d-models/info",
                "main_js": f"/assets/{main_js}",
                "web_tool": "/web-tool/index.html",
            }
            results["http_ms"] = {
                name: asyncio.run(_http_load(base, path, 300, 10))
                for name, path in paths.items()
            }
            results["http_ms"]["asr_10s"] = asyncio.run(
                _http_load(
                    base,
                    "/asr",
                    50,
                    5,
                    files={"file": ("a.wav", _wav_bytes(10), "audio/wav")},
                )
            )
            results["wire_bytes"] = {
                name: _wire_bytes(base, path) for name, path in paths.items()
            }
            results["websocket"] = asyncio.run(_websocket_suite(port))
            results["rss_after_load_mb"] = round(memory() / 1e6, 1)
            if not skip_browser:
                results["browser"] = {
                    "frontend": _browser_metrics(base, "/"),
                    "web_tool": _browser_metrics(base, "/web-tool/index.html"),
                }
    finally:
        shutil.rmtree(ROOT / "chat_history" / CONF_UID, ignore_errors=True)
    return results


def main() -> None:
    """Parse arguments, run the suite and print JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-browser", action="store_true")
    args = parser.parse_args()
    rendered = json.dumps(run(args.skip_browser), indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
