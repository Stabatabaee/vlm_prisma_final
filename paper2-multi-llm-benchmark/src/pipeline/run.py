import argparse, yaml, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["paths"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    print("Loaded config:", args.config)
    print("✓ Pipeline stub ready (next: implement adapters, retrieval, and extraction).")

if __name__ == "__main__":
    main()
