import os
import gymnasium as gym
from stable_baselines3 import PPO
import mujoco.viewer
import time

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
ENV_VERSION = "v5"
ENV_ID = f"MobileManipulator-{ENV_VERSION}"
CHECKPOINT_DIR = "ppo_checkpoints"

# Find the latest checkpoint
def get_latest_checkpoint():
    base_dir = "ppo_checkpoints"
    subdirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir)
               if os.path.isdir(os.path.join(base_dir, d)) and ENV_VERSION in d]
    if not subdirs:
        raise FileNotFoundError(f"No training runs found for {ENV_VERSION} in {base_dir}")
    subdirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    latest_dir = subdirs[0]

    # Get latest .zip in that folder
    files = [f for f in os.listdir(latest_dir) if f.endswith(".zip")]
    files.sort(key=lambda f: os.path.getmtime(os.path.join(latest_dir, f)), reverse=True)
    if not files:
        raise FileNotFoundError(f"No model checkpoint found in {latest_dir}")
    return os.path.join(latest_dir, files[0])

model_path = get_latest_checkpoint()
print(f"[INFO] Loading model: {model_path}")

# Create environment and load model
env = gym.make(ENV_ID)
model = PPO.load(model_path)

mj_model = env.unwrapped.model
mj_data = env.unwrapped.data

obs, info = env.reset()

# Launch MuJoCo viewer
with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
    print("[INFO] MuJoCo viewer running. Close the window to exit.")

    for step in range(300):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        viewer.sync()
        print(f"[Step {step}] EE Pos: {env.unwrapped.get_end_effector_position()}, Goal: {env.unwrapped.goal}")

        if terminated or truncated:
            obs, info = env.reset()

        time.sleep(0.02)

env.close()
