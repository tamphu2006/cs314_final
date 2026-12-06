"""Exercise the interface with a fixed sequence of actions (not an inference policy)."""
from diagnosis_env import DiagnosticEnv, load_config


def main():
    config = load_config()
    print("Conditions:", config["conditions"])
    print("Available tests:", list(config["tests"]))
    env = DiagnosticEnv(config, seed=0)
    obs = env.reset()
    print("Start:", obs)
    obs, reward, done, info = env.step(("test", "T4"))
    print("After T4:", obs, "reward:", reward, "info:", info)
    obs, reward, done, info = env.step(("diagnose", "D1"))
    print("After diagnosis:", obs, "reward:", reward, "info:", info)


if __name__ == "__main__":
    main()
