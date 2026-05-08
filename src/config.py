import yaml
from pathlib import Path

def load_config(config_path="config.yaml"):
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found {config_path}")
    
    with open(config_path, 'r', encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config 


cfg = load_config("src\config.yaml")