import os
from huggingface_hub import hf_hub_download

def download_model():
    repo_id = "google/mt5-base"
    files_to_download = [
        "config.json",
        "pytorch_model.bin",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "spiece.model",
        "generation_config.json"
    ]
    
    print(f"Starting download of {repo_id}...")
    for file in files_to_download:
        try:
            print(f"Downloading {file}...")
            hf_hub_download(repo_id=repo_id, filename=file, local_dir="./model_cache", local_dir_use_symlinks=False)
        except Exception as e:
            print(f"Error downloading {file}: {e}")

if __name__ == "__main__":
    download_model()
