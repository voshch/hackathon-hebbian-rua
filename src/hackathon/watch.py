"""Live view of the newest agent run: `hk watch` serves a page that polls the run folder.

`hk solve` writes each run to data/agents/<agent>/<time>/: output.log (everything the
agent prints, through `teed`), and whatever the agent saves, such as look frames
(*.jpg) and steps.jsonl. The page shows the newest frame, the steps, the scene graph
of the last step and the output, refreshed every second, and switches to a new run
as soon as one starts.
"""

import json
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TextIO
from urllib.parse import parse_qs, urlparse

from hackathon.settings import data_directory

SPINNER = "\r\033[K"
LOG_LINES = 400
LIVE_SECONDS = 20.0
FRAME_NAME = re.compile(r"^[\w.-]+\.(jpg|jpeg|png)$")


class _Tee:
    """Write to the terminal and to the run's log; spinner frames stay on the terminal."""

    def __init__(self, stream: TextIO, log: TextIO) -> None:
        self._stream = stream
        self._log = log

    def write(self, text: str) -> int:
        if not text.startswith(SPINNER):
            self._log.write(text.replace(SPINNER, ""))
            self._log.flush()
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


@contextmanager
def teed(path: Path) -> Iterator[None]:
    """Copy stdout and stderr into path for as long as the block runs. Inside another
    teed block (an agent built on another agent) it adds nothing: lines are already
    copied once."""
    if isinstance(sys.stdout, _Tee):
        yield
        return
    with path.open("a", buffering=1) as log:
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(out, log), _Tee(err, log)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = out, err


def runs_root() -> Path:
    return data_directory() / "agents"


def latest_run(root: Path) -> Path | None:
    """The run folder (agent/time) changed most recently."""
    runs = [path for path in root.glob("*/*") if path.is_dir()]
    return max(runs, key=_changed, default=None)


def _changed(run: Path) -> float:
    return max(
        (item.stat().st_mtime for item in run.iterdir()), default=run.stat().st_mtime
    )


def snapshot(run: Path | None) -> dict[str, object]:
    """Everything the page shows, read fresh from the run folder."""
    if run is None:
        return {"run": None}
    steps = []
    steps_file = run / "steps.jsonl"
    if steps_file.is_file():
        for line in steps_file.read_text(errors="replace").splitlines():
            try:
                steps.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line still being written
    log_file = run / "output.log"
    log = (
        log_file.read_text(errors="replace").splitlines()[-LOG_LINES:]
        if log_file.is_file()
        else []
    )
    frames = sorted(item.name for item in run.iterdir() if FRAME_NAME.match(item.name))
    changed = _changed(run)
    return {
        "run": f"{run.parent.name}/{run.name}",
        "changed": changed,
        "live": time.time() - changed < LIVE_SECONDS,
        "frames": frames,
        "steps": [
            {key: value for key, value in step.items() if key != "graph"}
            for step in steps
        ],
        "graph": steps[-1].get("graph", "") if steps else "",
        "log": log,
    }


class _Handler(BaseHTTPRequestHandler):
    root: Path

    def do_GET(self) -> None:
        url = urlparse(self.path)
        run = latest_run(self.root)
        if url.path == "/":
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", PAGE.encode())
        elif url.path == "/state":
            self._send(
                HTTPStatus.OK, "application/json", json.dumps(snapshot(run)).encode()
            )
        elif url.path == "/frame":
            name = parse_qs(url.query).get("name", [""])[0]
            path = run / name if run is not None and FRAME_NAME.match(name) else None
            if path is None or not path.is_file():
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"no such frame")
            else:
                self._send(HTTPStatus.OK, "image/jpeg", path.read_bytes())
        else:
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")

    def _send(self, status: HTTPStatus, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def serve(bind: str, port: int, root: Path | None = None) -> None:
    handler = type("Handler", (_Handler,), {"root": root or runs_root()})
    with ThreadingHTTPServer((bind, port), handler) as server:
        server.serve_forever()


PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent Watch</title>
<style>
:root { --bg:#f2f5f7; --panel:#fff; --ink:#15212b; --muted:#5d6c78; --line:#d5dde3; --accent:#0b6e8a;
  --ok:#2f7d4a; --ok-bg:#e2f3e7; --bad:#b42318; --bad-bg:#fde7e5; --warn:#a15c07; --warn-bg:#fbefdc;
  --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace; --sans: system-ui, "Segoe UI", sans-serif; }
@media (prefers-color-scheme: dark) { :root { --bg:#0e151b; --panel:#151f27; --ink:#e2e9ef; --muted:#98a8b4; --line:#2a3945;
  --accent:#4fb3cf; --ok:#6cc08a; --ok-bg:#163222; --bad:#f2796d; --bad-bg:#3d1a17; --warn:#e0a04a; --warn-bg:#3a2a12; color-scheme: dark; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.45 var(--sans); padding: 14px max(14px, 2vw) 24px; }
header { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; margin-bottom: 12px; }
h1 { font-size: 18px; margin: 0; }
.pill { font: 600 12px var(--mono); padding: 4px 9px; border-radius: 99px; }
.live { background: var(--ok-bg); color: var(--ok); } .idle { background: var(--line); color: var(--muted); }
.live::before { content: "\\25CF  "; animation: blink 1.2s infinite; }
@keyframes blink { 50% { opacity: .25; } }
@media (prefers-reduced-motion: reduce) { .live::before { animation: none; } }
.meta { color: var(--muted); font: 12px var(--mono); }
.grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.1fr); gap: 12px; }
@media (max-width: 900px) { .grid { grid-template-columns: minmax(0, 1fr); } }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 9px; padding: 10px 12px; min-width: 0; }
.card h2 { font-size: 13px; margin: 0 0 8px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; display: flex; justify-content: space-between; }
img { width: 100%; border-radius: 6px; display: block; background: var(--line); }
.strip { display: flex; gap: 6px; overflow-x: auto; margin-top: 8px; }
.strip img { width: 84px; flex: none; cursor: pointer; opacity: .7; } .strip img.on { opacity: 1; outline: 2px solid var(--accent); }
table { width: 100%; border-collapse: collapse; font: 12.5px var(--mono); }
td, th { text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 500; }
.o-ok { color: var(--ok); } .o-bad { color: var(--bad); } .o-stop { color: var(--warn); }
pre { margin: 0; font: 12px/1.5 var(--mono); white-space: pre-wrap; word-break: break-word; }
#log { height: 360px; overflow: auto; background: var(--bg); border-radius: 6px; padding: 8px; }
#graph { max-height: 300px; overflow: auto; }
.stack { display: grid; gap: 12px; align-content: start; }
label { font: 12px var(--sans); color: var(--muted); text-transform: none; letter-spacing: 0; }
</style>
<header>
  <h1>Agent Watch</h1>
  <span id="status" class="pill idle">waiting</span>
  <span class="meta" id="run">no run yet: start one with hk solve &lt;agent&gt;</span>
</header>
<div class="grid">
  <div class="stack">
    <div class="card"><h2><span>Camera</span><span id="framename"></span></h2>
      <img id="frame" alt="newest frame the agent looked at">
      <div class="strip" id="strip"></div></div>
    <div class="card"><h2><span>Scene graph after the last step</span></h2><pre id="graph"></pre></div>
  </div>
  <div class="stack">
    <div class="card"><h2><span>Steps</span><span id="score"></span></h2>
      <div style="overflow-x:auto"><table><thead><tr><th>#</th><th>move</th><th>outcome</th><th>try</th><th>judge ok</th></tr></thead><tbody id="steps"></tbody></table></div></div>
    <div class="card"><h2><span>Output</span><label><input type="checkbox" id="follow" checked> follow</label></h2><div id="log"><pre id="logtext"></pre></div></div>
  </div>
</div>
<script>
let pinned = null, lastRun = null, lastFrames = 0;
const $ = (id) => document.getElementById(id);
function cls(outcome) { return outcome === "ok" ? "o-ok" : outcome === "stop" ? "o-stop" : "o-bad"; }
async function tick() {
  let s;
  try { s = await (await fetch("/state", { cache: "no-store" })).json(); } catch (e) { $("status").textContent = "server gone"; return; }
  if (!s.run) return;
  if (s.run !== lastRun) { pinned = null; lastRun = s.run; lastFrames = 0; }
  $("status").className = "pill " + (s.live ? "live" : "idle");
  $("status").textContent = s.live ? "running" : "finished";
  $("run").textContent = s.run + "  ·  updated " + new Date(s.changed * 1000).toLocaleTimeString();
  const frames = s.frames;
  if (frames.length !== lastFrames) {
    lastFrames = frames.length;
    const strip = $("strip"); strip.replaceChildren();
    for (const f of frames) { const i = document.createElement("img"); i.src = "/frame?name=" + encodeURIComponent(f); i.alt = f; i.title = f;
      i.onclick = () => { pinned = pinned === f ? null : f; show(frames); }; strip.appendChild(i); }
  }
  show(frames);
  const body = $("steps"); body.replaceChildren();
  let lastTruth = null;
  for (const st of s.steps) {
    const tr = document.createElement("tr");
    const ok = st.truth ? Object.entries(st.truth).filter(([, v]) => v).map(([k]) => k) : [];
    lastTruth = st.truth || lastTruth;
    const move = st.move ? st.move[0] + " \\u2192 " + st.move[1] : (st.blocked && Object.keys(st.blocked).length ? "blocked: " + Object.keys(st.blocked).join(", ") : "\\u2014");
    for (const [text, c] of [[st.step], [move], [st.outcome || "\\u2026", cls(st.outcome)], [st.attempts ?? ""], [ok.join(", ")]]) {
      const td = document.createElement("td"); td.textContent = text; if (c) td.className = c; tr.appendChild(td); }
    body.appendChild(tr);
  }
  if (lastTruth) { const v = Object.values(lastTruth); $("score").textContent = v.filter(Boolean).length + " / " + v.length + " in place (ground truth)"; }
  $("graph").textContent = s.graph || "";
  $("logtext").textContent = s.log.join("\\n");
  if ($("follow").checked) $("log").scrollTop = $("log").scrollHeight;
}
function show(frames) {
  const name = pinned || frames[frames.length - 1];
  if (!name) return;
  const src = "/frame?name=" + encodeURIComponent(name);
  if (!$("frame").src.endsWith(src)) $("frame").src = src;
  $("framename").textContent = name + (pinned ? " (pinned, click again to follow)" : "");
  for (const i of $("strip").children) i.classList.toggle("on", i.alt === name);
}
tick(); setInterval(tick, 1000);
</script>
"""
