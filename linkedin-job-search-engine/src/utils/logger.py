import logging

def get_logger(name="job-search"):
	logger = logging.getLogger(name)
	if not logger.handlers:
		logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
	return logger
