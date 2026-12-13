"""Download a pinned model snapshot from the Hugging Face Hub.

    python scripts/download_model.py qwen3.8-27b --output /tmp/pdw/models/qwen3.8-27b
"""
import argparse
from pathlib import Path

MODELS = {
    # Hybrid model of the report: 64 layers, 48 Gated DeltaNet + 16 full attention (every 4th layer).
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
    # Full-attention model used for the selector comparison (Table 1, Appendix A).
    "qwen3-4b-instruct-2507": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=sorted(MODELS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, revision = MODELS[args.name]
    print(f"{repo} @ {revision} -> {args.output}")
    from huggingface_hub import snapshot_download

    snapshot_download(repo, revision=revision, local_dir=args.output,
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.py"])


if __name__ == "__main__":
    main()
