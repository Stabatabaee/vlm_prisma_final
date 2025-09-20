#!/usr/bin/env python
"""
Run multi-LLM benchmark with PRIME schema-enforcing prompt.
"""

import os
import argparse
import json
from pathlib import Path
from datetime import datetime

from src.adapters import OpenAIAdapter, AnthropicAdapter, HFAdapter, LLMConfig

# -------------------------------------------------------------------
# Load the PRIME extraction prompt
# -------------------------------------------------------------------
PROMPT_FILE = Path("prompts/prime_extraction_v1.txt")
if not PROMPT_FILE.exists():
    raise FileNotFoundError(f"Prompt file not found: {PROMPT_FILE}")
PROMPT = PROMPT_FILE.read_text().strip()


def run_and_save(adapter, model_name: str, outdir: Path):
    """Run one model against the PRIME prompt and save JSON output."""
    try:
        out = adapter.run(PROMPT)
        # Extract raw text response
        text = out.text if hasattr(out, "text") else str(out)

        # Save raw JSON (already validated downstream)
        fname = outdir / f"{model_name}.json"
        with open(fname, "w") as f:
            f.write(text if isinstance(text, str) else json.dumps(text, indent=2))

        print(f"✅ {model_name} -> {fname}")
    except Exception as e:
        print(f"❌ {model_name} failed: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai-model", type=str, default=None)
    parser.add_argument("--anthropic-model", type=str, default=None)
    parser.add_argument("--hf-model", type=str, default=None)
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(f"outputs/runs/{ts}")
    outdir.mkdir(parents=True, exist_ok=True)

    if args.openai_model:
        cfg = LLMConfig(provider="openai", model=args.openai_model)
        adapter = OpenAIAdapter(cfg)
        run_and_save(adapter, f"openai_{args.openai_model}", outdir)

    if args.anthropic_model:
        cfg = LLMConfig(provider="anthropic", model=args.anthropic_model)
        adapter = AnthropicAdapter(cfg)
        run_and_save(adapter, f"anthropic_{args.anthropic_model}", outdir)

    if args.hf_model:
        cfg = LLMConfig(provider="hf", model=args.hf_model, device="cuda")
        adapter = HFAdapter(cfg)
        run_and_save(adapter, f"hf_{args.hf_model.replace('/', '_')}", outdir)


if __name__ == "__main__":
    main()
