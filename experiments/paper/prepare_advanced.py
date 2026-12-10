"""Download the pinned C-Eval and MMLU Parquet splits used by the paper."""

from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent


def main():
    snapshot_download(
        repo_id="ceval/ceval-exam",
        revision="617524a00b307ff6f9933702f724131fe12ca7ce",
        repo_type="dataset",
        allow_patterns="*/val-*.parquet",
        local_dir=ROOT / "datasets/ceval",
    )
    snapshot_download(
        repo_id="cais/mmlu",
        revision="c30699e8356da336a370243923dbaf21066bb9fe",
        repo_type="dataset",
        allow_patterns=("all/dev-*.parquet", "all/test-*.parquet"),
        local_dir=ROOT / "datasets/mmlu",
    )


if __name__ == "__main__":
    main()
