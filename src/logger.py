"""
Provides the default logger for this submodule. 
Use this logger for all logging within the module to ensure consistent configuration and control.
"""

import logging

DEMUN_LOGGER_NAME = "demun"
logger = logging.getLogger(DEMUN_LOGGER_NAME)
logger.addHandler(logging.NullHandler())

def get_logger() -> logging.Logger:
    return logger