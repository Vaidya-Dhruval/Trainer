import os
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
ENV_VERSION = "v5"
ENV_ID = f"MobileManipulator-{ENV_VERSION}"
CHECKPOINT_DIR = "ppo_checkpoints"
EPISODES = 10

# Find latest checkpoint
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
print(f"[INFO] Evaluating model: {model_path}")

# Load environment and model
env = gym.make(ENV_ID)
model = PPO.load(model_path)

# Metrics
successes = 0
total_distance = 0.0

for ep in range(EPISODES):
    obs, info = env.reset()
    done = False
    ep_distance = 0.0
    step_count = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        ep_distance += info.get("distance_to_goal", 0.0)

        if terminated or truncated:
            done = True
            if info.get("success", False):
                successes += 1

    avg_distance = ep_distance / step_count
    total_distance += avg_distance
    print(f"[Episode {ep+1}] Avg Distance: {avg_distance:.4f}, Success: {info.get('success', False)}")

env.close()

# Final results
success_rate = successes / EPISODES * 100
avg_distance = total_distance / EPISODES

print(f"[RESULT] Success Rate: {success_rate:.2f}% | Avg Distance: {avg_distance:.4f}")
