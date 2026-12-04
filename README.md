# Mental-health text classifier — deploy

## Run locally with Docker
    docker build -t mh-classifier .
    docker run -p 7860:7860 -e API_KEY=change-me mh-classifier
    curl -X POST localhost:7860/predict -H "Content-Type: application/json" \
         -H "X-API-Key: change-me" -d '{"text":"I cannot stop worrying"}'

## Hugging Face Spaces (free, 16 GB RAM)
1. huggingface.co → New Space → SDK: **Docker** → Blank.
2. Upload every file in this folder (git or the web UI; the .joblib is 5 MB, fine).
3. Space → Settings → Variables and secrets → add secret `API_KEY`.
4. URL: https://<user>-<space>.hf.space/predict

## Render / Railway / Fly.io / Google Cloud Run
Point them at this folder (or a GitHub repo with it); they detect the Dockerfile
and set PORT themselves. Set `API_KEY` as an environment variable.
The process uses ~300 MB of RAM, so pick an instance with at least 512 MB.

## Endpoints
- GET  /health
- POST /predict   {"text": "..."} or {"texts": ["...", "..."]}   (header X-API-Key if API_KEY is set)
