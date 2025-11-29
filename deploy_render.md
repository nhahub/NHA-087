# Deploy to Render (one-click / GitHub-linked)

Render is a simple way to get a public HTTPS URL for your app.

Quick steps:

1) Push this repository to GitHub (or connect an existing repo).
2) Create an account on https://render.com and connect your GitHub repo.
3) Choose "Web Service" and Render will read `render.yaml` in this repo and create the service automatically. If you prefer manual configuration:
   - Choose the branch (main) and set the build command to blank, start command to:
     `uvicorn app:app --host 0.0.0.0 --port 8000`
   - Use the Dockerfile to build a container.
4) After the build finishes Render provides a public HTTPS URL (e.g. https://singlecell-age-app.onrender.com)

Notes:
- Make sure `models/rf_pipeline.joblib` is present in the repo or Render has an appropriate `build` step that trains and saves the model. If you don't want the model file in the repo, use Render's Persistent Disks or provide a cloud storage URL and add code to `app.py` to download the artifact at startup.
