# Stage 4 - Hosting
# Pushes the front end to a public static Hugging Face Space. The page of the Space embeds the Streamlit app,
# which runs on Streamlit Community Cloud. A copy of the deployment files is stored in the Space as well.
import html
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

SPACE_NAME = "tourism-package-prediction-app"
HOSTING_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = HOSTING_DIR.parent / "deployment"
APP_URL_FILE = HOSTING_DIR / "streamlit_app_url.txt"
DEPLOY_FILES = ["app.py", "Dockerfile", "requirements.txt", "model_repo.txt"]

SPACE_README = """---
title: Tourism Package Prediction
emoji: ✈️
colorFrom: blue
colorTo: green
sdk: static
pinned: false
---

# Tourism Package Prediction

Front page of the Wellness Tourism Package purchase-prediction app. The Streamlit app runs on Streamlit Community Cloud
and loads the latest model from the Hugging Face Hub. The deployment files are in the `deployment` folder.
"""

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tourism Package Prediction</title>
<style>
  html, body {{ margin: 0; height: 100%; font-family: system-ui, sans-serif; background: #0e1117; color: #fafafa; }}
  header {{ display: flex; flex-wrap: wrap; gap: 8px; justify-content: space-between; padding: 10px 16px; background: #1a1f2b; font-size: 14px; }}
  a {{ color: #7cc4ff; }}
  iframe {{ border: 0; width: 100%; height: 900px; background: #fff; }}
</style>
</head>
<body>
<header>
  <span>&#9992;&#65039; Wellness Tourism Package - purchase prediction</span>
  <span><a href="{url}" target="_blank" rel="noopener">Open the app in a new tab</a> (a sleeping app needs a moment to wake up)</span>
</header>
<iframe src="{url}/?embed=true" title="Tourism Package Prediction app"></iframe>
</body>
</html>
"""


def read_app_url():
    url = APP_URL_FILE.read_text().strip().rstrip("/") if APP_URL_FILE.exists() else ""
    if not re.fullmatch(r"https://[a-z0-9-]+\.streamlit\.app", url):
        sys.exit(f"Write the address of the Streamlit app (https://<name>.streamlit.app) into {APP_URL_FILE}.")
    return url


def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Add it as a Colab secret / GitHub Actions secret and try again.")
    missing = [f for f in DEPLOY_FILES if not (DEPLOY_DIR / f).exists()]
    if missing:
        sys.exit(f"Deployment files missing in {DEPLOY_DIR}: {missing}")
    app_url = read_app_url()

    api = HfApi(token=token)
    space_id = f"{api.whoami()['name']}/{SPACE_NAME}"
    api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)

    staging = Path(tempfile.mkdtemp())
    (staging / "index.html").write_text(PAGE.format(url=html.escape(app_url, quote=True)), encoding="utf-8")
    (staging / "README.md").write_text(SPACE_README, encoding="utf-8")
    (staging / "deployment").mkdir()
    for name in DEPLOY_FILES:
        shutil.copy(DEPLOY_DIR / name, staging / "deployment" / name)
    api.upload_folder(folder_path=str(staging), repo_id=space_id, repo_type="space", commit_message="Deploy front end")

    # Confirm that the files really are in the Space, so that a failed upload fails the pipeline
    uploaded = set(api.list_repo_files(space_id, repo_type="space"))
    expected = {"index.html", "README.md"} | {f"deployment/{f}" for f in DEPLOY_FILES}
    if not expected <= uploaded:
        sys.exit(f"Files missing in the Space: {sorted(expected - uploaded)}")
    print("Files in the Space:", ", ".join(sorted(expected)))
    print("The Space embeds the app at:", app_url)
    print(f"Hugging Face Space: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
