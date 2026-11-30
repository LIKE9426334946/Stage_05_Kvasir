import argparse
import yaml
from pathlib import Path


def load_config():
    project_root = Path(__file__).parents[1]

    parser = argparse.ArgumentParser(description="加载自定义参数")
    parser.add_argument("--model", type=str, default=None, help="覆盖当前模型名称")
    args = parser.parse_args()

    with open(project_root / "config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if args.model is not None:
        config["model"]["name"] = args.model
    return config
