"""Loopback-only UI. One serialized command lane, latest immutable snapshot, no frame backlog."""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import os
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from demo_ui.analytics import read_evaluation, read_training_log
from demo_ui.presentation import SENSORS
from demo_ui.recording import (
    EpisodeReader,
    contained,
    export_episode,
    import_episode,
    json_safe,
    sha256,
)

from .simulation import config, worker
from .trace import picture

STATIC = Path(__file__).parent / "static"
ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "demo_samples/tab2"
EVAL = ROOT / "evaluation/results"


def files(root, pattern):
    return sorted(
        str(p.relative_to(root).as_posix())
        for p in root.rglob(pattern)
        if p.is_file() and p.resolve().is_relative_to(root.resolve())
    )


def first_intervention(reader):
    """Index only an actual action change, never just the detection of a threat."""
    with (reader.folder / "steps.jsonl").open("rb") as stream:
        for i in range(len(reader)):
            if json.loads(stream.readline()).get("changed") is True:
                return i
    return None


MAIN_CHECKPOINT = "critic_warmup/c23_candidates/c23_seed1_upd2000.pt"


def catalog(checkpoints, output):
    all_models = files(checkpoints, "*.pt")
    if MAIN_CHECKPOINT in all_models:
        models = [MAIN_CHECKPOINT]
    else:
        models = all_models
        # Prefer the validation-selected bundle. Keep historical runs selectable.
        models.sort(key=lambda n: (
            Path(n).name != "c23_best_val.pt",
            "warmup_c23.pt" not in n,
            "c23" not in n,
            n,
        ))
    return dict(
        models=models,
        sensors=SENSORS,
        evaluations=files(EVAL, "*.json"),
        logs=files(ROOT / "logs", "*.jsonl"),
        samples=[
            p.stem
            for p in sorted(SAMPLES.glob("*.png"))
            if "preview" not in p.stem
            and (p.stem.startswith("c23_") or p.stem.startswith("mau_"))
        ],
        runs=sorted(
            [p.parent.name for p in output.glob("*/manifest.json")], reverse=True
        ),
        simulator=importlib.util.find_spec("metadrive") is not None,
        torch=importlib.util.find_spec("torch") is not None,
    )


class Studio:
    def __init__(self, checkpoints, output, replay_only=False):
        self.root, self.output = Path(checkpoints).resolve(), Path(output).resolve()
        self.replay_only = replay_only
        self.proc = self.pipe = self.reader = None
        self.commands = queue.Queue(12)
        self.change = threading.Condition()
        self.state = dict(
            rev=0,
            mode="idle",
            playing=False,
            speed=1,
            init=None,
            model=None,
            snap=None,
            index=0,
            count=0,
            error="",
            history=[],
            health=None,
        )
        self.last_seen = time.monotonic()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def publish(self, **changes):
        with self.change:
            self.state = dict(self.state, rev=self.state["rev"] + 1, **changes)
            self.change.notify_all()

    def view(self, after=-1):
        with self.change:
            self.last_seen = time.monotonic()
            if not self.change.wait_for(lambda: self.state["rev"] != after, 1):
                return None
            return self.state

    def call(self, cmd, data=None):
        result = queue.Queue(1)
        self.commands.put_nowait((cmd, data or {}, result))
        ok, value = result.get(timeout=360)
        if not ok:
            raise ValueError(value)
        return value

    def shutdown(self):
        if not self.proc:
            return
        try:
            if self.proc.is_alive():
                self.pipe.send(("quit", {}))
                self.proc.join(6)
        except (EOFError, OSError):
            pass
        finally:
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(3)
            self.pipe.close()
            self.proc = self.pipe = None

    def rpc(self, name, **data):
        if self.replay_only:
            raise ValueError(
                "Chế độ chỉ phát lại. Mở lại không kèm --replay-only để chạy mô hình."
            )
        if name == "status" and importlib.util.find_spec("torch") is None:
            return dict(cuda=False, gpu=None, torch=None, simulator=False, panda=False)
        if self.proc is None:
            ctx = multiprocessing.get_context("spawn")
            self.pipe, child = ctx.Pipe()
            self.proc = ctx.Process(
                target=worker, args=(child, self.root, self.output), daemon=True
            )
            self.proc.start()
            child.close()
        try:
            self.pipe.send((name, data))
            if not self.pipe.poll(300):
                raise TimeoutError(
                    "Khởi tạo quá 300 giây. Kiểm tra RAM và trình điều khiển đồ họa."
                )
            ok, result = self.pipe.recv()
        except TimeoutError:
            # A late response must never be consumed as the next step.
            self.shutdown()
            self.publish(
                mode="idle", playing=False, init=None, snap=None, model=None, history=[]
            )
            raise
        except (EOFError, OSError) as exc:
            self.shutdown()
            self.publish(
                mode="idle", playing=False, init=None, snap=None, model=None, history=[]
            )
            raise ValueError(
                "Tiến trình đã dừng. Kiểm tra RAM, tài nguyên MetaDrive và GPU. "
                + str(exc)
            ) from exc
        if not ok:
            raise ValueError(result)
        return result

    def stop(self):
        if self.state["mode"] == "live" and self.proc:
            self.rpc("stop")
        self.reader = None
        self.publish(
            mode="idle",
            playing=False,
            init=None,
            snap=None,
            history=[],
            error="",
            count=0,
            index=0,
        )

    def seek(self, i, play=False):
        if self.reader is None:
            raise ValueError("Cần mở bản ghi trước.")
        row, rgb, top = self.reader.frame(i)
        if row.get("trace_file"):
            path = contained(self.reader.folder, row["trace_file"])
            if path.stat().st_size > 2 * 1024**2 or sha256(path) != row.get(
                "trace_sha256"
            ):
                raise ValueError("Không xác minh được dữ liệu trung gian của bước này.")
            saved = json.loads(path.read_bytes())
            for key in ("trace", "scene", "next_image"):
                row[key] = saved[key]
        row.update(
            image=picture(rgb), t=i, top=picture(top) if top is not None else None
        )
        history = self.state["history"]
        if self.state.get("snap") and i == self.state["index"] + 1:
            history = history[-31:] + [row["action_executed"]]
        else:
            history = [
                self.reader.row(j)["action_executed"]
                for j in range(max(0, i - 31), i + 1)
            ]
        self.publish(
            snap=row,
            index=i,
            playing=play and i + 1 < len(self.reader),
            history=history,
        )

    def advance(self, play):
        s = self.state
        if s["mode"] == "replay":
            if s["index"] + 1 >= s["count"]:
                self.publish(playing=False)
                return
            self.seek(s["index"] + 1, play)
        elif s["mode"] == "live":
            row = self.rpc("step")
            self.publish(
                snap=row,
                index=row["t"],
                count=row["t"] + 1,
                playing=play and not row["done"],
                history=s["history"][-31:] + [row["action_executed"]],
            )
        else:
            raise ValueError("Khởi tạo môi trường hoặc mở bản ghi trước.")

    def command(self, cmd, data):
        s = self.state
        if cmd == "stop":
            self.stop()
            self.shutdown()
            self.publish(model=None)
        elif cmd == "status":
            self.publish(health=self.rpc("status"))
        elif cmd == "pause":
            self.publish(playing=False)
        elif cmd == "play":
            if s["mode"] == "idle":
                raise ValueError("Cần khởi tạo trước.")
            if s["mode"] == "replay" and s["index"] + 1 >= s["count"]:
                self.seek(0)
            if s["mode"] == "live" and (s["snap"] or {}).get("done"):
                raise ValueError("Đã kết thúc. Chọn Chạy lại.")
            self.publish(playing=True, error="")
        elif cmd == "speed":
            if data["value"] not in (0.25, 0.5, 1, 2):
                raise ValueError("Tốc độ chưa hỗ trợ.")
            self.publish(speed=data["value"])
        elif cmd == "step":
            if s["playing"]:
                raise ValueError("Tạm dừng trước khi chạy một bước.")
            try:
                self.advance(False)
            except Exception:
                if s["mode"] == "live":
                    self.shutdown()
                    self.publish(
                        mode="idle",
                        init=None,
                        snap=None,
                        playing=False,
                        model=None,
                        history=[],
                    )
                raise
        elif cmd == "reset" and self.reader:
            self.seek(0)
        elif cmd in ("open", "reset", "load"):
            if s["playing"]:
                raise ValueError("Tạm dừng trước khi thay đổi phiên.")
            if cmd == "reset":
                if s["mode"] != "live":
                    raise ValueError("Chưa có phiên mô phỏng.")
                data = dict(s["init"]["cfg"], random=False)
            else:
                config(data)
                if s["mode"] == "live":
                    raise ValueError("Dừng phiên hiện tại trước khi đổi thiết lập.")
                model = self.rpc("load", args=data)
                self.publish(model=model, error="")
                if cmd == "load":
                    return model
            self.stop()
            result = self.rpc("open", raw=data)
            self.publish(init=result, mode="live", playing=data.get("play") is True)
        elif cmd == "experiment":
            if s["playing"]:
                raise ValueError("Tạm dừng trước khi thử đầu vào.")
            if data.get("history") == "live" and s["mode"] != "live":
                raise ValueError("Lịch sử này cần phiên trực tiếp.")
            return self.rpc("experiment", data=data)
        elif cmd == "replay":
            if s["mode"] == "live":
                raise ValueError("Dừng mô phỏng trước khi chuyển sang phát lại.")
            reader = EpisodeReader(contained(self.output, data["name"]))
            if not len(reader):
                raise ValueError("Bản ghi chưa có bước hoàn chỉnh.")
            reader.frame(0)
            intervention = first_intervention(reader)
            self.reader = reader
            m = reader.metadata
            cfg = dict(
                m.get("env_cfg", {}),
                seed=m.get("map_seed"),
                shield=m.get("safety_shield"),
            )
            self.publish(
                mode="replay",
                init=dict(
                    cfg=m.get("effective", cfg),
                    episode=m.get("episode", reader.folder.name),
                    session=m.get("session"),
                    model=m.get("model"),
                    first_change=intervention,
                    folder=reader.folder.name,
                ),
                snap=None,
                playing=False,
                count=len(reader),
                history=[],
                error="",
            )
            try:
                self.seek(0)
            except Exception:
                self.stop()
                raise
        elif cmd == "seek":
            self.seek(int(data["index"]))
        else:
            raise ValueError("Lệnh không hợp lệ.")

    def loop(self):
        due = 0
        while True:
            try:
                cmd, data, result = self.commands.get(
                    timeout=max(0, due - time.monotonic())
                    if self.state["playing"]
                    else None
                )
            except queue.Empty:
                if time.monotonic() - self.last_seen > 12:
                    self.publish(
                        playing=False, error="Tạm dừng vì mất kết nối với trình duyệt."
                    )
                    continue
                dt = self.state["init"]["cfg"].get("dt", 0.1)
                due = time.monotonic() + dt / self.state["speed"]
                try:
                    self.advance(True)
                except Exception as exc:
                    if self.state["mode"] == "live":
                        self.shutdown()
                        self.publish(
                            mode="idle",
                            init=None,
                            snap=None,
                            playing=False,
                            model=None,
                            history=[],
                            error=str(exc),
                        )
                    else:
                        self.publish(playing=False, error=str(exc))
                continue
            if cmd == "quit":
                self.shutdown()
                result.put((True, None))
                return
            try:
                result.put((True, self.command(cmd, data)))
            except Exception as exc:
                result.put((False, str(exc)))


def serve(studio):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, mime="application/json", status=200):
            if not isinstance(data, bytes):
                data = json.dumps(
                    data,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=lambda x: json_safe(x),
                ).encode()
            self.send_response(status)
            for k, v in [
                ("Content-Type", mime),
                ("Content-Length", str(len(data))),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
                ("Cross-Origin-Resource-Policy", "same-origin"),
                (
                    "Content-Security-Policy",
                    "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
                ),
            ]:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def handle_request(self, post=False):
            path = urlparse(self.path)
            params = dict((k, v[0]) for k, v in parse_qs(path.query).items())
            key = path.path
            port = self.server.server_address[1]
            host = self.headers.get("Host", "")
            if (
                host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or self.headers.get("Origin", "http://" + host) != "http://" + host
            ):
                return self.send({}, status=403)
            if post:
                if self.headers.get("X-C23") != "studio":
                    return self.send({}, status=403)
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= (512 * 1024**2 if key == "/import" else 262144):
                    raise ValueError("Kích thước dữ liệu không hợp lệ.")
                if key == "/import":
                    import tempfile

                    with tempfile.TemporaryFile() as f:
                        while n:
                            part = self.rfile.read(min(n, 1048576))
                            if not part:
                                raise ValueError("Tệp tải lên bị gián đoạn.")
                            f.write(part)
                            n -= len(part)
                        return self.send(
                            dict(name=import_episode(f, studio.output).folder.name)
                        )
                if not key.startswith("/cmd/"):
                    return self.send({}, status=404)
                command = key[5:]
                if command == "quit":
                    return self.send({}, status=404)
                return self.send(studio.call(command, json.loads(self.rfile.read(n))))
            if key == "/view":
                state = studio.view(int(params.get("after", -1)))
                if (
                    state
                    and state["playing"]
                    and state["snap"]
                    and params.get("compact") == "1"
                ):
                    snap = dict(state["snap"])
                    snap.pop("trace", None)
                    snap.pop("scene0", None)
                    snap.pop("next_image", None)
                    state = dict(state, snap=snap)
                if state and state["snap"]:
                    state = dict(
                        state,
                        init={
                            k: v
                            for k, v in state["init"].items()
                            if k not in ("scene", "image")
                        },
                    )
                return self.send(state)
            if key == "/catalog":
                return self.send(
                    dict(catalog(studio.root, studio.output), replay=studio.replay_only)
                )
            if key == "/sample":
                name = params["name"]
                if name not in catalog(studio.root, studio.output)["samples"]:
                    raise ValueError("Mẫu không hợp lệ.")
                suffix = "_23d.json" if name.startswith("mau_") else "_sensors.json"
                with Image.open(SAMPLES / (name + ".png")) as im:
                    return self.send(
                        dict(
                            image=picture(np.array(im)),
                            state=json.loads((SAMPLES / (name + suffix)).read_text()),
                        )
                    )
            if key == "/evaluation":
                return self.send(read_evaluation(contained(EVAL, params["name"])))
            if key == "/log":
                return self.send(
                    read_training_log(contained(ROOT / "logs", params["name"]))
                )
            if key == "/export":
                if studio.state["mode"] == "live":
                    raise ValueError("Dừng mô phỏng trước khi xuất.")
                f = Path(export_episode(contained(studio.output, params["name"])))
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(f.stat().st_size))
                self.send_header(
                    "Content-Disposition", 'attachment; filename="c23.zip"'
                )
                self.end_headers()
                with f.open("rb") as fp:
                    while chunk := fp.read(1048576):
                        self.wfile.write(chunk)
                return
            asset = contained(STATIC, key[1:] or "index.html")
            if asset.is_file() and asset.suffix in (
                ".html",
                ".js",
                ".css",
                ".woff2",
                ".svg",
            ):
                return self.send(
                    asset.read_bytes(),
                    {
                        ".js": "text/javascript",
                        ".html": "text/html; charset=utf-8",
                        ".css": "text/css",
                        ".woff2": "font/woff2",
                        ".svg": "image/svg+xml",
                    }[asset.suffix],
                )
            self.send({}, status=404)

        def do_GET(self):
            try:
                self.handle_request(self.command == "POST")
            except (ConnectionError, BrokenPipeError):
                pass
            except Exception as exc:
                self.send(dict(error=str(exc) or "Không đọc được dữ liệu."), status=400)

        do_POST = do_GET

    return Handler


def main():
    p = argparse.ArgumentParser(description="c23 · Phòng mô phỏng")
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--output-dir", default="demo_runs")
    p.add_argument("--replay-only", action="store_true")
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    app = Studio(args.checkpoint_dir, args.output_dir, args.replay_only)
    with ThreadingHTTPServer(("127.0.0.1", args.port), serve(app)) as http:
        url = f"http://127.0.0.1:{http.server_port}"
        print("c23 · Mở " + url + " · Ctrl+C để đóng", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.call("quit")
