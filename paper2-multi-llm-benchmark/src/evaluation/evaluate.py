import argparse, yaml
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    print("✓ Eval stub loaded. Will compare predictions to gold using availability/coverage/yield.")
if __name__ == "__main__":
    main()
