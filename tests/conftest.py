import os

from dotenv import load_dotenv

load_dotenv()

# No test may reach Weights & Biases, whatever key the machine happens to hold.
os.environ["WANDB_MODE"] = "disabled"
