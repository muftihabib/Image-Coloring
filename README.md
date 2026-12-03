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

## Live on GitHub Pages (no server)

The site runs the model **in the visitor's browser** (ONNX Runtime Web), so
GitHub Pages is all that is needed and images never leave the device.

1. Push to `main`.
2. Repo **Settings → Pages → Source: GitHub Actions** (one time).
3. The `deploy-pages` workflow downloads the Caffe weights, converts them to
   ONNX (`scripts/convert_to_onnx.py`, ~64 MB) and publishes `web/`.

Live at: https://muftihabib.github.io/Image-Coloring/

To try the static site locally: `python scripts/convert_to_onnx.py`, then
`python -m http.server 8123 --directory web`. The FastAPI server in `src/`
is an optional local/CLI alternative.
