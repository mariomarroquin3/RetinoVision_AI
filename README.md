# RetinoVision AI

Diabetic retinopathy grading from retinal fundus photographs, with visual explanations and an explicit "not sure" answer when the evidence is ambiguous.

> Academic and demonstration project. It is not a medical device and must not be used for clinical diagnosis. Spanish documentation: [README_ES.md](README_ES.md).

## What it does

- Grades a fundus image into one of five severity levels (0 = no retinopathy, 4 = proliferative).
- Shows a Grad-CAM heat map so a person can check whether the network looks at retinal lesions or at irrelevant artifacts such as lens reflections.
- Flags the result as uncertain when three or more classes compete closely or the top probability is low, instead of forcing a grade.
- Explains the result in plain language using a small local knowledge base. If no language-model key is configured or the API fails, it falls back to a deterministic template built from the same context.
- Lists eye-care centers in El Salvador. The curated directory is documented source by source in [FUENTES.md](FUENTES.md); anything from live OpenStreetMap queries is shown with an "unverified" warning.

## Model

- **Backbone:** `tf_efficientnet_b3.ns_jft_in1k` (EfficientNet-B3, pretrained) through `timm`.
- **Formulation:** ordinal regression (`num_classes=1`) with decision thresholds calibrated by directly optimizing quadratic weighted kappa (QWK). Grades are ordered, so confusing "none" with "mild" is a smaller error than confusing it with "proliferative", and accuracy alone hides that.
- **Preprocessing:** adaptive crop, Ben Graham illumination normalization, circular mask, resize to 512x512, ImageNet normalization.
- **Explainability:** Grad-CAM on the `conv_head` activation.
- **Data:** EyePACS Diabetic Retinopathy (Kaggle), about 35,000 labeled images and heavily imbalanced: most images are grade 0 and grades 3 and 4 are rare.

## Results

Validation QWK is **0.7806**, measured on a single fold (fold 0) at native 512x512 resolution. This is a validation number from one split, not a cross-validated or independent test result, and it should be read that way.

## Limitations

- One validation fold; no external validation on images from other cameras or populations.
- Severe and proliferative grades are rare in the training data.
- Natural-language explanations are generated from a local knowledge base and are not medical advice.
- The model has not been evaluated for clinical use.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The app starts at `http://127.0.0.1:5000`. The checkpoint loads on the first request that needs it, so that request is slower.

If you have a CUDA GPU, install the matching `torch` and `torchvision` build from https://pytorch.org/get-started/locally/ before `pip install -r requirements.txt`.

For production, use `gunicorn -w 1 -b 0.0.0.0:8000 app:app`. Each worker keeps its own copy of the model in memory.

### Optional configuration

Copy `.env.example` to `.env`. `OPENROUTER_API_KEY` enables the language-model explanation; leave it empty to use the local template. The key is never committed.

## Project layout

```
app.py                Flask server: pages and JSON API
inference.py          Model loading, preprocessing, Grad-CAM, uncertainty rule
rag.py                Explanation generation (retrieval + template fallback)
rag_knowledge.py      Local clinical knowledge base
model/                Trained checkpoint
templates/, static/   Web interface
FUENTES.md            Sources and verification for the eye-care directory
```

## API

| Route | Purpose |
|---|---|
| `POST /api/clasificar` | Receives an image and returns the grade, probabilities, uncertainty flag and Grad-CAM overlay |
| `POST /api/explicar` | Plain-language explanation of a result |
| `GET /api/salud` | Model status for health checks |

Pages: `/` home, `/clasificador` classifier, `/metricas` metrics, `/acerca` methodology, `/lugares-de-ayuda` help centers.
