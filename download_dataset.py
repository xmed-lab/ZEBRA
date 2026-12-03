"""Download the preprocessed dataset; archive extraction is a separate step."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local_dir", default="./NSD_fsLR", help="Dataset destination")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="McGregorW/NSD_fsLR",
        repo_type="dataset",
        local_dir=args.local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )


if __name__ == "__main__":
    main()
