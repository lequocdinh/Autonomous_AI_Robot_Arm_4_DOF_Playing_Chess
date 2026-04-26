import json
import os

# Tìm config.json ở thư mục cha (lên 1 cấp)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
config_path = os.path.join(parent_dir, "config.json")

with open(config_path, "r", encoding="utf-8") as f:
    config = json.load(f)
    PROJECT_PATH = config["PROJECT_PATH"]
