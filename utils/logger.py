"""
Merkezi logger — projenin her yerinde aynı format kullanılır.
Single Responsibility: sadece loglama sorumluluğu taşır.
"""

import logging
from utils.config import Config


def get_logger(name: str) -> logging.Logger:
    """
    Her modül kendi adıyla logger alır.
    Örnek: logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(Config.LOG_LEVEL)

    return logger
