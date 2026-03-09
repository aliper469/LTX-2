from getpass import getpass
from huggingface_hub import snapshot_download

token = ""

snapshot_download(
    repo_id="google/gemma-3-12b-it",
    local_dir=r"C:\Users\aliha\Desktop\APOGEO\gemma-3-12b-it-clean",
    token=token,
    local_dir_use_symlinks=False,
)
print("Download finished")