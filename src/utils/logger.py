"""
Structured Logging Configuration for the Multi-Agent System.

Provides total visibility into agent interactions, LLM calls, and state
transitions. Every agent execution, routing decision, and state mutation
is logged with timestamps, log levels, and module names.

Usage:
    from src.utils.logger import get_logger, setup_logging
    
    setup_logging()  # Call once at application startup
    logger = get_logger("my_module")
    logger.info("Something happened")
"""

import logging
import os
import sys


# Custom log format with timestamp, level, and module context
LOG_FORMAT = "[%(asctime)s] [%(levelname)-7s] [%(name)-20s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Track whether logging has been configured
_logging_configured = False


def setup_logging(level: str = None) -> None:
    """
    Configure the root logger with structured formatting.
    
    Should be called once at application startup. Subsequent calls are no-ops
    to prevent duplicate handler registration.
    
    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR).
               Defaults to LOG_LEVEL environment variable, or INFO.
    """
    global _logging_configured
    if _logging_configured:
        return

    # Determine log level from argument, env var, or default
    log_level_str = level or os.getenv("LOG_LEVEL", "INFO")
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove any existing handlers to prevent duplicates
    root_logger.handlers.clear()

    # Console handler with structured format (force UTF-8 for Windows compatibility)
    console_stream = open(sys.stdout.fileno(), mode='w', encoding='utf-8', closefd=False)
    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    root_logger.addHandler(console_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("google").setLevel(logging.WARNING)

    _logging_configured = True

    root_logger.info("Logging initialized at %s level", log_level_str.upper())


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger instance.
    
    Args:
        name: The logger name, typically the module or component name.
              Convention: 'agent.Researcher', 'orchestrator', 'state'.
    
    Returns:
        A configured logging.Logger instance.
    """
    return logging.getLogger(name)
