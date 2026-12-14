# RetinoVision AI

[Español](README_ES.md) · English

Web app that grades **diabetic retinopathy** (5 stages, 0–4) from retinal fundus photographs and shows
*why* with Grad-CAM heatmaps. Built for the EUREKA competition (health sciences) in El Salvador.

> **Academic demo, not a medical device.** Results must never be used for clinical diagnosis. Any
> finding has to be confirmed by an eye-care professional.
>
> The web interface is currently in **Spanish**.

## Features

- **Grading with explainability** — EfficientNet-B3 ordinal-regression model with Grad-CAM over the last
  convolutional layer.
- **Uncertainty abstention** — when the model's score falls very close to a decision threshold (two neighboring stages
  equally plausible), the app names both stages and recommends seeing a professional instead of showing a
  single class as if it were reliable.
- **Plain-language explanation (RAG)** — retrieves passages from a local clinical knowledge base and writes the
  explanation with an LLM via [OpenRouter](https://openrouter.ai) (optional). Without an API key, or if the
  call fails, it falls back to a deterministic template: the feature never breaks.
- **Care-center map** — verified directory of ophthalmology centers (public MINSAL network in El Salvador, with
  sources in [`FUENTES.md`](FUENTES.md)) plus live OpenStreetMap search, distance to the nearest center and
  WhatsApp sharing.
- **Follow-up tools** — printable PDF report, local history with trend comparison (stored only in your browser),
  calendar reminder (`.ics`) for the next check-up, and a "this looks wrong" feedback report.

## Quick start

Requires Python 3.10+. The model checkpoint (43 MB) is included in the repository.

```bash
git clone https://github.com/mariomarroquin3/streamlit_app_v2.git
cd streamlit_app_v2
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000> and go to **Clasificador** to upload an image (JPG/PNG).

> **PyTorch:** for a CUDA GPU, install the matching `torch`/`torchvision` build from
> <https://pytorch.org/get-started/locally/> before `pip install -r requirements.txt`. CPU works out of the box.

### Configuration

Copy `.env.example` to `.env`. Everything is optional.

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Enables LLM-written explanations. Without it, a local template is used. |
| `OPENROUTER_MODEL` | Preferred free model; a fallback chain is tried automatically on errors/rate limits. |
| `FLASK_DEBUG=1` | Flask debug mode (off by default). |
| `HOST` / `PORT` | Bind address/port (defaults: `127.0.0.1` / `5000`). Use `HOST=0.0.0.0` to open it on your LAN. |

### Production

```bash
gunicorn -w 1 -b 0.0.0.0:8000 app:app
```

Each worker loads its own copy of the model; keep `-w 1` on small machines. Rate limits (per IP) are in
memory, so with several workers use a shared backend such as Redis.

## About the model

| | |
|---|---|
| Architecture | `tf_efficientnet_b3.ns_jft_in1k` via [timm](https://github.com/huggingface/pytorch-image-models), one continuous output (ordinal regression) |
| Decision rule | 4 thresholds, tuned to maximize QWK, map the score to stages 0–4 |
| Input | 512×512 — adaptive crop, Ben Graham illumination normalization, circular mask, ImageNet statistics |
| Training data | [EyePACS (Kaggle)](https://www.kaggle.com/c/diabetic-retinopathy-detection) |
| Reported metric | **QWK 0.7806** on validation fold 0 (epoch 18) |

Be aware of what that number means:

- It was measured on **one validation fold**, not an independent test set, and the thresholds were tuned on
  that same fold, so it is likely optimistic. F1, AUC and accuracy are **not** reported because they were
  not measured.
- The percentages shown per class are **not calibrated probabilities**. The model outputs a single score; the
  per-class bars are a visual approximation based on the distance to the decision thresholds.
- Trained only on EyePACS images. On two external public datasets (not used for training or tuning) it reached
  QWK 0.86 (IDRiD, n=455) and 0.80 (APTOS 2019, balanced sample of 500), with referable-DR sensitivity of
  0.93–0.98. See [External validation](#external-validation).
- It is **not reliable for the intermediate stages**: *mild* and *moderate* are often predicted as a more
  severe stage, so the app tends to over-estimate severity. Treat the stage as a screening hint, not a diagnosis.
- The hardest boundary is *no retinopathy* vs. *mild*.

### External validation

Thresholds untouched, single forward pass, bootstrap 95 % CI. "Referable" = moderate or worse.

| Dataset | QWK (95 % CI) | Referable sensitivity | Referable specificity | AUC |
|---|---|---|---|---|
| IDRiD (455 images) | 0.862 (0.833–0.886) | 0.928 | 0.914 | 0.982 |
| APTOS 2019 (500 images, 100 per grade) | 0.803 (0.765–0.834) | 0.977 | 0.625* | 0.934 |

\* Specificity is low because the sample is balanced; re-weighted to APTOS' natural class frequencies it is
about 0.87 (sensitivity about 0.95). Recall for *mild* and *moderate* is only 0.18–0.39. Details, caveats and the
scripts to reproduce this are in [`evaluation/`](evaluation/README.md). This is not a clinical validation.

## API

| Route | Description |
|---|---|
| `POST /api/clasificar` | Multipart image upload → stage, score, per-class bars, Grad-CAM images. 15/min per IP |
| `POST /api/explicar` | Plain-language explanation of a result (RAG). 10/min per IP |
| `POST /api/reportar` | Stores a "this looks wrong" report (metadata only, never the image). 5/min per IP |
| `GET /api/salud` | Model health check |

Pages: `/` (home), `/clasificador`, `/metricas`, `/acerca`, `/lugares-de-ayuda`.

## Project layout

```
app.py              Flask server: pages + JSON API, rate limiting
inference.py        Model loading, preprocessing, Grad-CAM, uncertainty detection
rag.py              LLM explanation with fallback chain and template fallback
rag_knowledge.py    Local clinical knowledge base used for retrieval
model/              Model checkpoint (weights + thresholds)
evaluation/         External-validation scripts and per-image scores (no images)
templates/ static/  Jinja2 pages, CSS and JavaScript (map, classifier, history)
FUENTES.md          Sources and verification of the care-center directory
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Privacy

Uploaded images are processed in memory and never stored. The history lives in your browser's
`localStorage`. Feedback reports contain only numeric metadata and an optional comment.

## License

[MIT](LICENSE). The EyePACS dataset has its own terms; see the Kaggle competition page.
