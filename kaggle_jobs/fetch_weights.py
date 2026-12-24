"""Run once on Kaggle (no GPU). Saves the official Patram weights as this notebook's output,
so later GPU runs mount them and never need the Hugging Face token.
Needs a Kaggle secret named HF_TOKEN."""
from huggingface_hub import snapshot_download
from kaggle_secrets import UserSecretsClient

snapshot_download("bharatgenai/Patram1.5-7B", revision="02bef1fe7f87ee19288aacca852a7314567e3d96",
                  local_dir="/kaggle/working/patram", token=UserSecretsClient().get_secret("HF_TOKEN"))
print("weights saved")
