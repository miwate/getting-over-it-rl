"""Python side of the GOI RL Bridge. The wire protocol is documented in plugin/Server.cs.

Smoke test (stdlib only; launches the game, exercises every command, then quits it):
    python -m goi_env.client --game-dir "C:/.../steamapps/common/Getting Over It"
"""
import ctypes
import os
import socket
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

if os.name == "nt":  # the launcher's start lock and window control; a client in WSL connects through goi_jax.bridge
    import msvcrt
    from ctypes import wintypes

from .layout import AHEAD, DEAD_ENDS, FLOORS, OBS_FIELDS, dead_ends  # noqa: E402,F401


def free_port():
    """A localhost TCP port nothing is listening on right now (other software may own fixed ones)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def _one_game_starting():
    """Machine-wide lock: BepInEx rewrites its shared config file as each game starts, and games that start together
    come up without the mod. Windows releases the lock if its holder dies."""
    with open(os.path.join(tempfile.gettempdir(), "goi-rl-start.lock"), "a+b") as f:
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.2)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def start(game_dir, port=None, width=640, height=360, args=(), headless=None, **config):
    """Launch the game in RL mode and connect to it; returns (process, client). Config as in GoiClient.configure;
    args are extra launch flags (e.g. "-goi-colliders").

    Without rendering the game starts minimized, or headless (Unity's -batchmode -nographics: no window and no
    graphics device) with headless=True or GOI_HEADLESS=1. The physics is the same: 300 steps from the start, and an
    exported state played on, match a windowed game exactly (2026-10-24). A game that turns rendering on later needs
    its window.

    Games start one at a time, across all processes, until their level has loaded. A game quits when its client
    disconnects.
    """
    port = port or free_port()
    exe = Path(game_dir) / "GettingOverIt.exe"
    if headless is None:
        headless = os.environ.get("GOI_HEADLESS") == "1"
    headless = headless and not config.get("render")
    if headless:
        args = ("-batchmode", "-nographics", *args)
    if save_root := os.environ.get("GOI_SAVE_ROOT"):
        saves = Path(save_root).resolve() / f"game-{port}"  # one per game: games sharing a folder write the same files
        saves.mkdir(exist_ok=True)
        args = (*args, "-goi-save-root", str(saves))
    with _one_game_starting():
        proc = subprocess.Popen([str(exe), "-goi-rl", "-goi-port", str(port), "-screen-fullscreen", "0",
                                 "-screen-width", str(width), "-screen-height", str(height), *args], cwd=game_dir)
        try:
            client = GoiClient(port=port, width=width, height=height, **config)
        except BaseException:
            proc.kill()  # a game we launched but couldn't reach would never quit on its own
            raise
    if not config.get("render") and not headless:
        show_window(proc.pid, False)
    return proc, client


def show_window(pid, shown):
    """Show or minimize a game's window, without activating it. With rendering off its frames are blank, and 8-10
    windows on the desktop presenting ~20 frames a second each kept the GPU's memory at full clock: the RTX 3090 drew
    110 W instead of 35 W. A game that is to render must be shown first (a minimized window may not render)."""
    user32 = ctypes.windll.user32
    windows = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            windows.append(hwnd)
        return True

    user32.EnumWindows(each, 0)
    # Unity applies the window size set at connect a frame later, which can restore a minimized window (2 of 10):
    # minimizing checks again for 3 s
    for _ in range(1 if shown else 12):
        for hwnd in windows:
            if shown or not user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 4 if shown else 7)  # SW_SHOWNOACTIVATE, SW_SHOWMINNOACTIVE
        if not shown:
            time.sleep(0.25)
    return len(windows)


class GoiClient:
    """Lockstep connection to one game instance.

    Actions are the mouse input the game reads each physics step (the controller turns it into cursor motion).
    """

    def __init__(self, port=5555, timeout=180.0, sock=None, **config):
        deadline = time.monotonic() + 180
        while sock is None:  # the bridge starts listening a few seconds after launch (a minute or more on a loaded machine)
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            except OSError as e:
                if time.monotonic() > deadline:
                    raise ConnectionError(
                        f"no bridge on port {port} after 180 s. Is the game running with -goi-rl? With BepInEx's "
                        "default disk logging, at most 5 modded games can run from one install at a time.") from e
                time.sleep(0.5)
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(timeout)  # the first reply waits for the level to load
        self.configure(**config)
        self.sock.settimeout(30)

    def configure(self, k=4, n_rays=16, ray_length=10.0, render=False, width=0, height=0, head_rays=0, head_length=4.0,
                  props=False):
        """k physics steps (1/120 s each) per action; width/height 0 keeps the window size; head_rays: distances to
        the terrain from the hammer head, after the pot's rays; props: then the nearest loose prop (the bucket on its
        rope, the hat): in range, its offset and velocity from the pot, its rotation's sine and cosine, its spin."""
        self.obs_size = self._int(b"k" + struct.pack("<iifiiiif", k, n_rays, ray_length, int(render), width, height,
                                                      head_rays, head_length))
        if props:
            self.obs_size = self._int(b"b" + struct.pack("<i", 1))
        self._obs = struct.Struct(f"<{self.obs_size + 1}f")  # then a status: 1 while the pot touches the Snake
        self.on_snake = False
        return self.obs_size

    def reset(self):
        return self._obs_call(b"r")

    def step(self, mouse_x, mouse_y):
        return self._obs_call(b"s" + struct.pack("<ff", mouse_x, mouse_y))

    def save_state(self):
        return self._int(b"v")

    def load_state(self, state_id):
        obs = self._obs_call(b"l" + struct.pack("<i", state_id))
        if obs is None:
            raise KeyError(f"unknown state id {state_id}")
        return obs

    def place(self, along, lift=0.5, angle=90.0, dx=0.0):
        """Put the climber on the route at distance `along` instead of the bottom, the pot (dx, lift) from the route point
        and the hammer pointing at `angle` degrees; the rest of the level as at the start. None if it overlaps the level
        there (place again, or reset)."""
        return self._obs_call(b"p" + struct.pack("<ffff", along, dx, lift, angle))

    def dump_engine(self, tag):
        """Write the engine's live state (bodies, joints, colliders, settings) to BepInEx/goi-rl-engine-state-<tag>.jsonl,
        to find what differs between two runs that should match. Derived from game data: never commit it."""
        self._call(b"e" + struct.pack("<i", tag))

    def dump_native(self, tag, after_step=False):
        """Write the native Box2D world (bodies in list order, fixtures with their convex shapes, contacts with full
        manifolds, joints with impulses) to BepInEx/goi-rl-native-<tag>.jsonl, now or right after the next physics
        step's solve (the climber's joints lose their impulses at the end of every action). A negative tag also
        searches memory for where the engine settings live. Derived from game data: never commit it."""
        self._call(b"n" + struct.pack("<ii", tag, int(after_step)))

    def controller(self):
        """The controller's constants as a dict (the plugin's 'controller' row): deadzone, sensitivity, trackpad,
        epsilons, the three AnimationCurves (keys, tangents, weights, wrap modes, and Unity's own Evaluate on grids),
        the hammer's and pot's static/sliding friction materials, PlayerControl's cached motor structs, the friction
        scripts' thresholds, the code literals, a Mono float probe, and the step recorder's script-field names."""
        import json
        return json.loads(bytes(self._call(b"q")).decode("utf-8"))

    def record_step(self, mouse_x, mouse_y):
        """One physics step at K = 1, exactly as step() runs it, returned as a binary record (bytes): script state
        before / after the controller / after the step, the native Box2D world right before and after Simulate, and the
        events in between. Decode with goi_jax.parity.states.parse_record. Derived from game data: never commit it."""
        return bytes(self._call(b"w" + struct.pack("<ff", mouse_x, mouse_y)))

    def geometry(self):
        """Every fixture of the current physics world with its shape, and the collider/body/joint index tables that
        records use (bytes; goi_jax.parity.states.parse_geometry). Derived from game data: never commit it."""
        return bytes(self._call(b"g"))

    def route(self):
        """The level route and Observe's level constants as a dict (plugin GameRoute.cs): LevelSpline's segments
        (Curvy approximation cache, distances, interpolation points), the lake / Snake / space-zone colliders, ray
        layers, and probes of the game's own spline queries. Derived from game data: never commit it."""
        import json
        return json.loads(bytes(self._call(b"u")).decode("utf-8"))

    def observe(self):
        """The observation of the current state without stepping (as step() would return it after record_step)."""
        return self._obs_call(b"o")

    def export_state(self, state_id):
        """A saved state as bytes, which import_state loads in any other game (another launch too)."""
        data = bytes(self._call(b"x" + struct.pack("<i", state_id)))
        if not data:
            raise KeyError(f"unknown state id {state_id}")
        return data

    def import_state(self, data):
        """Exported state bytes as a new saved state in this game; returns its id."""
        state_id = self._int(b"i" + struct.pack("<i", len(data)) + bytes(data))
        if state_id < 0:
            raise ValueError("the state doesn't fit this game (another level layout or plugin version)")
        return state_id

    def drop_state(self, state_id):
        """Free a saved state in the game (each holds ~1 KB there until dropped)."""
        self._call(b"d" + struct.pack("<i", state_id))

    def frame(self):
        """The image rendered after the last step (needs render=True): width, height, and an RGB array (height, width,
        3) with rows top-down (a view: the game sends the raw RGB24 bytes of the screen, rows bottom-up)."""
        data = self._call(b"f")
        width, height = struct.unpack_from("<ii", data)
        if len(data) != 8 + width * height * 3:
            raise RuntimeError(f"a {width}x{height} frame of {len(data) - 8} bytes is not RGB24")
        return width, height, np.frombuffer(data, np.uint8, offset=8).reshape(height, width, 3)[::-1]

    def audio(self):
        """The game's sound since the last call (it plays only while rendering): sample rate, channels, and float32
        samples, interleaved."""
        data = self._call(b"a")
        rate, channels = struct.unpack_from("<ii", data)
        return rate, channels, np.frombuffer(data, np.float32, offset=8)

    def close(self):
        """Quit the game and close the connection."""
        try:
            self._call(b"c")
        finally:
            self.sock.close()

    def _call(self, msg):
        self.sock.sendall(msg)
        (n,) = struct.unpack("<i", self._recv(4))
        return self._recv(n)

    def _recv(self, n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            r = self.sock.recv_into(view[got:])
            if not r:
                raise ConnectionError("the game closed the connection")
            got += r
        return buf

    def _obs_call(self, msg):
        data = self._call(msg)
        if not data:
            return None
        *obs, snake = self._obs.unpack(data)
        self.on_snake = snake > 0
        return dead_ends(tuple(obs))

    def _int(self, msg):
        return struct.unpack("<i", self._call(msg))[0]


def _smoke_test():
    import argparse
    import os
    import random

    ap = argparse.ArgumentParser(description="Launch the game in RL mode and exercise every bridge command.")
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="install folder (or set GOI_GAME_DIR)")
    ap.add_argument("--port", type=int, help="default: a free port, or 5555 with --no-launch")
    ap.add_argument("--no-launch", action="store_true", help="connect to a game that is already running")
    args = ap.parse_args()
    if not args.no_launch and not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")

    proc, c = (None, GoiClient(port=args.port or 5555)) if args.no_launch else start(args.game_dir, args.port,
                                                                                         headless=False)
    try:
        obs = c.reset()
        print("reset:", {f: round(v, 3) for f, v in zip(OBS_FIELDS, obs)})
        print("rays:", [round(r, 2) for r in obs[len(OBS_FIELDS):]])

        rng = random.Random(0)
        acts = [(rng.uniform(-3.5, 3.5), rng.uniform(-3.5, 3.5)) for _ in range(300)]
        t = time.perf_counter()
        for a in acts[:200]:
            obs = c.step(*a)
        print(f"200 random steps, rendering off: {200 / (time.perf_counter() - t):.0f} steps/s; "
              f"pot at ({obs[0]:.2f}, {obs[1]:.2f})")

        def worst(run1, run2):
            return max(abs(x - y) for a, b in zip(run1, run2) for x, y in zip(a, b))

        sid, saved = c.save_state(), obs
        original = [c.step(*a) for a in acts[200:]]
        print(f"load restores the saved observation: max diff {worst([saved], [c.load_state(sid)]):.3g}")
        replay1 = [c.step(*a) for a in acts[200:]]
        c.load_state(sid)
        replay2 = [c.step(*a) for a in acts[200:]]
        c.configure(render=True, width=640, height=360)
        c.load_state(sid)
        t = time.perf_counter()
        replay3 = [c.step(*a) for a in acts[200:]]
        rate = 100 / (time.perf_counter() - t)
        print(f"100 steps, replay 1 vs replay 2 from the same save: max diff {worst(replay1, replay2):.3g}")
        print(f"100 steps, replay with rendering on ({rate:.0f} steps/s) vs off: max diff {worst(replay1, replay3):.3g}")
        print(f"100 steps, uninterrupted original vs replay after load: max diff {worst(original, replay1):.3g} "
              "(a load rebuilds the physics world, so these need not match)")
        blob = c.export_state(sid)
        twin = c.import_state(blob)
        c.load_state(twin)
        replay4 = [c.step(*a) for a in acts[200:]]
        print(f"100 steps, replay from the state exported ({len(blob)} bytes) and imported vs replay 1: "
              f"max diff {worst(replay1, replay4):.3g}")
        c.drop_state(sid)
        try:
            c.load_state(sid)
            print("drop_state: FAILED, the state still loads")
        except KeyError:
            print("drop_state: the state is gone")
        c.close()
        if proc:
            proc.wait(timeout=30)
    finally:
        if proc and proc.poll() is None:
            proc.kill()


if __name__ == "__main__":
    _smoke_test()
