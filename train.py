import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from datetime import datetime

# ---------------------------------------------------------
# Configurable environment version
# ---------------------------------------------------------
ENV_VERSION = "v5"
ENV_ID = f"MobileManipulator-{ENV_VERSION}"
TOTAL_TIMESTEPS = 50000  # Longer training

# Logging and checkpoint directories
RUN_NAME = datetime.now().strftime(f"%Y%m%d-%H%M%S-{ENV_VERSION}")
CHECKPOINT_DIR = os.path.join("ppo_checkpoints", RUN_NAME)
LOG_DIR = os.path.join("ppo_logs", RUN_NAME)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------------------------------------------------
# Create environment
# ---------------------------------------------------------
env = gym.make(ENV_ID)

# ---------------------------------------------------------
# Start fresh PPO model
# ---------------------------------------------------------
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=LOG_DIR)

# Set up TensorBoard logger
new_logger = configure(LOG_DIR, ["stdout", "tensorboard"])
model.set_logger(new_logger)

# Save checkpoints
checkpoint_callback = CheckpointCallback(
    save_freq=100_000,
    save_path=CHECKPOINT_DIR,
    name_prefix=f"ppo_{ENV_VERSION}"
)

# Train the model
model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback)
model.save(os.path.join(CHECKPOINT_DIR, f"ppo_{ENV_VERSION}_last"))

print(f"[INFO] Training completed and saved to {CHECKPOINT_DIR}")
env.close()
