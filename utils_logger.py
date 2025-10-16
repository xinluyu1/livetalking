import logging
from logging.handlers import RotatingFileHandler

MAX_SIZE = 500 * 1024 * 1024 # Maximum file size: 500 MB
BACKUP_COUNT = 2
FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
LOGGER_PATH = "logs/app.log"

console_handler = logging.StreamHandler()

# Configure logging
formatter = logging.Formatter(FORMAT)
console_handler.setFormatter(formatter)

logger = logging.getLogger("PaiiGen Real-Time Demo")
logger.setLevel(logging.INFO)
logger.addHandler(console_handler)
