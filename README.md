# ColorLens — AI Image Colorization Web App

Upload a black-and-white photo in the browser and get it back in color, with a
before/after slider and one-click download. Uses the pre-trained Zhang et al.
colorization network (OpenCV DNN) behind a FastAPI service.

## Structure

```
colorlens/
├── .github/workflows/ci.yml   # lint, download model, run tests
├── docker/Dockerfile.api      # production image
├── src/
│   ├── config.py              # loads params.yaml
│   ├── data/validate.py       # upload validation (type, size, decode, downscale)
│   ├── models/colorizer.py    # the colorization model wrapper
│   ├── models/cli.py          # command-line usage
│   ├── serving/app.py         # FastAPI app (API + serves the UI)
│   ├── serving/schemas.py     # response models
│   └── monitoring/metrics.py  # request count / errors / latency
├── web/                       # frontend (index.html + static/ css, js)
├── model/                     # prototxt, pts_in_hull.npy, .caffemodel (not in git)
├── data/samples/              # sample images
├── scripts/download_model.py  # fetches the ~129 MB weights
├── tests/                     # API + model tests
├── params.yaml  Makefile  requirements.txt  README.md
```

## Run it

```bash
pip install -r requirements.txt
python scripts/download_model.py      # one time
uvicorn src.serving.app:app --port 8000
```

Open http://localhost:8000, drop an image, done.

| Endpoint | Purpose |
|---|---|
| `POST /api/colorize` | multipart `file` → original + colorized (data URLs) |
| `GET /api/health` | liveness + model-loaded flag |
| `GET /api/metrics` | uptime, requests, errors, avg latency |

CLI: `python -m src.models.cli data/samples/OIP.jpeg output/out.jpg`

Tests: `pytest -q` · Docker: `docker build -f docker/Dockerfile.api -t colorlens .`

## Notes

- The `.caffemodel` is git-ignored (over GitHub's 100 MB limit). The original
  Berkeley download URLs are offline, so the script uses a community mirror.
- Output keeps the original resolution (images above 1600 px are downscaled).

## Deploy (live on the web)

The repo includes `render.yaml`. On https://render.com: **New → Blueprint →
connect this GitHub repo → Apply**. Render builds the Docker image (which
downloads the model) and gives you a public URL; every push to `main`
redeploys. The free tier sleeps when idle, so the first request after a
pause takes ~30–60 s.
