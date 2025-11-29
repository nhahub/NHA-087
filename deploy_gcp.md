# Deploy to Google Cloud Run (manual steps)

Prereqs:
- A GCP project with billing enabled
- gcloud CLI installed and authenticated: `gcloud auth login` and `gcloud config set project <PROJECT_ID>`

Steps (quick):

1) Build & push the container to Google Container Registry (gcr):

```bash
gcloud builds submit --tag gcr.io/<PROJECT_ID>/singlecell-age-app
```

2) Deploy to Cloud Run and make public:

```bash
gcloud run deploy singlecell-age-app \
  --image gcr.io/<PROJECT_ID>/singlecell-age-app \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated
```

3) After deploy the command will print a service URL like https://singlecell-age-app-xxxxx.a.run.app — open that to access the API and UI.

Optional: Use cloud build trigger (connect your GitHub repo) — push to main and Cloud Build can run `cloudbuild.yaml` to build & deploy automatically.
