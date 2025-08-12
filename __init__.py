from gymnasium.envs.registration import register

# v1 - Original environment
register(
    id="MobileManipulator-v1",
    entry_point="rl_unibody_trainer.mobile_env:MobileManipulatorEnv",
)

# v2 - Refined version
register(
    id="MobileManipulator-v2",
    entry_point="rl_unibody_trainer.mobile_env_v2:MobileManipulatorEnvV2",
)

# v3 - New version
register(
    id="MobileManipulator-v3",
    entry_point="rl_unibody_trainer.mobile_env_v3:MobileManipulatorEnvV3",
)

# v4 - New version
register(
    id="MobileManipulator-v4",
    entry_point="rl_unibody_trainer.mobile_env_v4:MobileManipulatorEnvV4",
)

# v5 - New version
register(
    id="MobileManipulator-v5",
    entry_point="rl_unibody_trainer.mobile_env_v5:MobileManipulatorEnvV5",
)