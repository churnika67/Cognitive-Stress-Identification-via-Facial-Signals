"""
Logging configuration for stress detection system.
"""

import logging
import logging.handlers
from pathlib import Path
from datetime import datetime
import sys
from typing import Optional

def setup_logger(
    name: str = "stress_detector",
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """
    Set up comprehensive logging for the stress detection system.
    
    Args:
        name: Logger name
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (optional)
        max_file_size: Maximum size of log file before rotation
        backup_count: Number of backup files to keep
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Set log level
    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file is specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # Prevent propagation to root logger
    logger.propagate = False
    
    return logger

def setup_error_logger(log_dir: str = "logs") -> logging.Logger:
    """
    Set up a dedicated error logger for critical issues.
    
    Args:
        log_dir: Directory to store error logs
    
    Returns:
        Error logger instance
    """
    error_logger = logging.getLogger("stress_detector.errors")
    error_logger.handlers.clear()
    
    # Create logs directory
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    # Error log file with timestamp
    timestamp = datetime.now().strftime("%Y%m%d")
    error_file = log_path / f"errors_{timestamp}.log"
    
    # File handler for errors only
    error_handler = logging.handlers.RotatingFileHandler(
        error_file,
        maxBytes=5 * 1024 * 1024,  # 5MB
        backupCount=10,
        encoding='utf-8'
    )
    error_handler.setLevel(logging.ERROR)
    
    # Detailed formatter for errors
    error_formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d\n'
            'Function: %(funcName)s\n'
            'Message: %(message)s\n'
            'Exception: %(exc_info)s\n'
            '{:-^50}\n',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    error_handler.setFormatter(error_formatter)
    
    error_logger.addHandler(error_handler)
    error_logger.setLevel(logging.ERROR)
    error_logger.propagate = False
    
    return error_logger

def log_performance(logger: logging.Logger):
    """
    Decorator for logging function performance.
    
    Args:
        logger: Logger instance to use
    """
    def decorator(func):
        import time
        from functools import wraps
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                execution_time = time.time() - start_time
                logger.debug(f"{func.__name__} executed in {execution_time:.4f}s")
                return result
            except Exception as e:
                execution_time = time.time() - start_time
                logger.error(f"{func.__name__} failed after {execution_time:.4f}s: {str(e)}")
                raise
        return wrapper
    return decorator

def log_exceptions(logger: logging.Logger):
    """
    Decorator for logging exceptions with full traceback.
    
    Args:
        logger: Logger instance to use
    """
    def decorator(func):
        from functools import wraps
        import traceback
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(
                    f"Exception in {func.__name__}: {str(e)}\n"
                    f"Traceback:\n{traceback.format_exc()}"
                )
                raise
        return wrapper
    return decorator

class PerformanceLogger:
    """Context manager for logging performance metrics."""
    
    def __init__(self, logger: logging.Logger, operation_name: str):
        self.logger = logger
        self.operation_name = operation_name
        self.start_time = None
    
    def __enter__(self):
        import time
        self.start_time = time.time()
        self.logger.debug(f"Starting {self.operation_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        if self.start_time:
            duration = time.time() - self.start_time
            if exc_type is None:
                self.logger.debug(f"Completed {self.operation_name} in {duration:.4f}s")
            else:
                self.logger.error(f"Failed {self.operation_name} after {duration:.4f}s")

# Global logger instances
main_logger = None
error_logger = None

def get_logger(name: str = "stress_detector") -> logging.Logger:
    """
    Get or create a logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    global main_logger
    
    if main_logger is None:
        log_dir = Path.cwd() / "logs"
        log_file = log_dir / "stress_detector.log"
        main_logger = setup_logger(
            name=name,
            log_level="INFO",
            log_file=str(log_file)
        )
    
    return main_logger

def get_error_logger() -> logging.Logger:
    """
    Get or create an error logger instance.
    
    Returns:
        Error logger instance
    """
    global error_logger
    
    if error_logger is None:
        error_logger = setup_error_logger()
    
    return error_logger