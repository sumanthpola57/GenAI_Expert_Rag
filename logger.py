import logging
import os
from datetime  import datetime


LOGS_DIR="logs"

os.makedirs(LOGS_DIR, exist_ok=True)


#one log file per run

__run__start_time__ = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

Run_log_file = os.path.join(LOGS_DIR, f"run_{__run__start_time__}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(Run_log_file),
        logging.StreamHandler()
    ]
)

def get_logger(name: str) -> logging.Logger:   
    """Get a logger instance with the specified name."""
    return logging.getLogger(name)