import os
import sys
import random
import logging

import torch
import numpy as np
from datetime import datetime

def set_random_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_logger() -> logging.Logger:
    """
    Sets up and returns a logger that logs to both console and file.
    Logs are saved in './log' folder with a timestamped filename.

    Returns:
        logging.Logger: Configured logger instance.
    """
    # Default log directory
    log_dir = os.path.join(os.getcwd(), 'log')
    os.makedirs(log_dir, exist_ok=True)

    # Log file with timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    log_file = os.path.join(log_dir, f"log-{timestamp}.txt")

    # Get the root logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # Avoid adding handlers multiple times
    if not logger.handlers:
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

        # File handler
        file_handler = logging.FileHandler(log_file)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    logger.info("Logger set up")
    return logger
logger = get_logger()

# Training Loop
def load_checkpoint(checkpoint_dir: str, 
                    model: torch.nn.Module, 
                    optimizer: torch.optim.Optimizer, 
                    scheduler: torch.optim.lr_scheduler.LRScheduler, 
                    device: torch.cuda.device | str) -> int:
    
    checkpoint_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    if not os.path.exists(checkpoint_path):
        logger.info("No checkpoint found. Starting training from scratch.")
        return 0
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    logger.info(f"Loaded checkpoint from {checkpoint_path}: epoch {epoch+1}, loss {loss:.6f}")
    return epoch + 1

def handle_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))