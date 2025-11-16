import csv
from datetime import datetime
import os


class Logger:
    def __init__(self, filename=None, header=None):
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"logs/logger_{timestamp}.csv"

        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

        self.filename = filename

        if header:
            with open(self.filename, "w", newline="") as f:
                writer = csv.writer(f, delimiter=",", quoting=csv.QUOTE_ALL)
                writer.writerow(header)

    def log(self, *args):
        # Flatten nested lists into strings
        row = [str(arg) if isinstance(arg, (list, dict)) else arg for arg in args]
        with open(self.filename, "a", newline="") as f:
            writer = csv.writer(f, delimiter=",", quoting=csv.QUOTE_ALL)
            writer.writerow(row)
