# simengine-py

Standalone, version-tolerant Python SDK for **SimEngine** (`SimEngineRL_v4` numeric IPC + optional `IMG1` vision channel).

## Install (one-time inside Conda `pt28`)

```bat
C:\Amir\App\Ananconda\Scripts\activate.bat pt28
cd simengine_py
pip install -e .
```

Optional extras:
- `pip install -e ".[gym]"` — adds `gymnasium` for `SimEngineGymEnv`
- `pip install -e ".[rl]"` — adds `gymnasium` + `stable-baselines3`
- `pip install -e ".[pettingzoo]"` — adds `pettingzoo` for `SimEngineParallelEnv`
- `pip install -e ".[vision]"` — adds `pillow` for saving PNG frames

Once installed, `import simengine` works from **any** project folder on disk (e.g. `D:\Projects\Simulator\FirstYesy\`).

## Quickstart

```python
from simengine import SimEngineClient

with SimEngineClient(map_name="SimEngineRL_v4") as sim:
    obs = sim.reset()
    res = sim.step({aid: [0.0, 0.0, 1.0] for aid in sim.agent_ids})
    print(sim.num_agents, res.rewards, res.terminated)
```

## Version Compatibility Rules

- Reads the 64-byte **`SimEngineRL_v4`** header (`magic=0x53494D34`, `version=4`) and dynamically discovers `agent_count`, `obs_dim`, and `action_dim` — **zero hardcoded agent counts, ray counts, or resolutions**.
- Reads the optional 24-byte **`IMG1`** header (`magic=0x494D4731`, `version=1`) from `<map_name>_img` and returns owned `(H, W, 3)` `np.uint8` copies (zero persistent `np.frombuffer` views).
- Raises `ProtocolError` only on incompatible major magic or unsupported protocol versions.

## Examples

1. `python examples/01_connect_and_step.py` — dynamic 1/2/N-agent loop.
2. `python examples/02_multi_agent_example.py` — independent per-agent actions.
3. `python examples/03_camera_vision_example.py` — live RGB camera observations (`CameraFrameReader`).

---

# راهنمای سریع فارسی (`simengine-py`)

این پکیج مستقل پایتون اجازه می‌دهد از **هر پوشه پروژه روی دیسک** با موتور SimEngine ارتباط بگیرید:

1. یک‌بار داخل محیط Conda نصب کنید:
   ```bat
   pip install -e .
   ```
2. پروتکل `SimEngineRL_v4` (هدر ۶۴ بایتی) و کانال تصویر اختیاری `IMG1` (هدر ۲۴ بایتی) به‌صورت پویا تعداد ایجنت‌ها، ابعاد مشاهده و ابعاد اکشن را می‌خوانند.
3. برای جلوگیری از خطای `BufferError` تمام آرایه‌ها کپی مستقل هستند و `close()` / `with` اتصال حافظه اشتراکی را امن می‌بندد.
