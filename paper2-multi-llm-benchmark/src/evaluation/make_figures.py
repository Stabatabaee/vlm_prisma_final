import argparse, yaml
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    print("✓ Figure stub loaded. Will read tables and emit plots to outputs/figures.")
if __name__ == "__main__":
    main()
