# Getting Over It RL

Reinforcement learning on *Getting Over It with Bennett Foddy*.

A plugin runs inside the game and lets Python control it over a local socket. The game moves only when Python asks,
and any moment can be saved and loaded.

<p align="center">
  <img src="media/climb.gif" width="480" alt="A network jumping from the anvil, swinging on the bucket and climbing the ice, its mouse input in the corner">
  <br>
  <sub>krzim's network playing the game. The circle is its mouse input.</sub>
</p>

## Features

- Step the physics in lockstep. One action is k physics steps of 1/120 s.
- Save and load the game state. Replays from a saved state are exact within a game session.
- Act through the game's mouse input.
- Read the pot and hammer state, contacts, progress along the route and distances to the terrain.
- Skip menus and sound, turn rendering off or run headless, and run several games in parallel.
- Use it as a Gymnasium environment or train with PPO (Stable-Baselines3).
- Simulate the physics on a GPU with a port of Box2D 2.3.1 in JAX (`goi_jax/box2d`).

## Requirements

- Windows x64 and the game on Steam (version 1.7).
- [BepInEx 5.4.23.5](https://github.com/BepInEx/BepInEx/releases/tag/v5.4.23.5) (x64).
- .NET SDK 6 or newer.
- [uv](https://docs.astral.sh/uv/) and Python 3.10+.

## Setup

1. Back up your save, which the game keeps in the registry. Close the game and run

   ```
   reg export "HKCU\Software\Bennett Foddy\Getting Over It" goi-backup.reg
   ```

   Restore it with `reg import goi-backup.reg`.

2. Extract the BepInEx zip into the game folder, next to `GettingOverIt.exe`.

3. Create `plugin/GameDir.props` with your install path

   ```xml
   <Project><PropertyGroup><GameDir>C:\Program Files (x86)\Steam\steamapps\common\Getting Over It</GameDir></PropertyGroup></Project>
   ```

   Build with `dotnet build plugin -c Release`. The build copies the plugin into `BepInEx/plugins`.

4. Run the smoke test

   ```
   uv sync
   uv run python -m goi_env.client --game-dir "C:\...\Getting Over It"
   ```

   It starts the game, runs every command and checks that replays match.

## Usage

```python
from goi_env.client import start

proc, game = start(game_dir)   # the game quits when the client disconnects
obs = game.reset()
obs = game.step(3.0, 0.0)      # mouse movement for one step
state = game.save_state()
obs = game.load_state(state)
game.close()
```

`GoiEnv` in `goi_env/env.py` wraps this as a Gymnasium environment. The reward is new progress along the route.

### Training

```
uv sync --extra train
uv run python scripts/train.py --name my-run
uv run python scripts/evaluate.py runs/my-run/checkpoints/<checkpoint>.zip
uv run python scripts/record.py runs/my-run/checkpoints/<checkpoint>.zip
```

The JAX port needs Linux or WSL and Python 3.12+ (`uv sync --extra jax`). Its tests are in `tests/box2d`.

## Notes

- RL mode never writes your save, but Unity stores the last window size in the registry. Restore your backup after a
  session.
- With BepInEx's log file on, one install runs at most 5 games. Set `[Logging.Disk] Enabled = false` in
  `BepInEx/config/BepInEx.cfg` to run more.
- The repo contains no game files. The build references the DLLs in your install.

## Credits

[krzim](https://github.com/krzim) wrote the Box2D port in JAX, and the plugin's WSL connection, native world reader and
step recorder. His game rules and trainer are in [his fork](https://github.com/krzim/getting-over-it-rl/tree/jax-engine).
His [network](https://huggingface.co/zimmerk4/getting-over-it-rl-jax) is the first known public agent to finish the
game.

## License

MIT, see [LICENSE](LICENSE). The Box2D port keeps Box2D's [license notice](goi_jax/box2d/LICENSE-Box2D.txt).
