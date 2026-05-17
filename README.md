# Zero-Shot Object Counting Demo — CS2203.CH201

A microservices demo system for zero-shot object counting in images using four different deep-learning methods. Upload an image, name the object you want to count, and compare results across models.

## Methods

| Method | Approach | Output |
|---|---|---|
| **CLIP-Count** | Sliding-window density map | Float count + heatmap overlay |
| **Florence-2** | Caption-to-phrase grounding | Integer count + bounding boxes |
| **Grounding DINO** | Open-set detection + NMS | Count + boxes + confidence scores |
| **Grounding DINO + CLIP** | Detection + contrastive re-ranking | Count + boxes + scores + removed count |

## Architecture

```
Browser
  └─► Frontend (Streamlit :8501)
        └─► Backend Gateway (FastAPI :8000)
              ├─► ClipCount Service  (FastAPI :8001)
              ├─► Florence2 Service  (FastAPI :8002)
              └─► GDino Service      (FastAPI :8003)
```

Each child service runs in its own Conda environment to avoid library version conflicts (different `transformers` and `torch` versions per model).

### Data Flow

```
User uploads image + selects method + enters object name
  → Frontend validates & base64-encodes image
  → POST /predict  to Gateway
  → Gateway routes to the correct child service
  → Child service runs inference, returns JSON
  → Gateway forwards response to Frontend
  → Frontend renders count + visualizations
```

## Project Structure

```
.
├── frontend/
│   ├── app.py              # Streamlit UI
│   └── requirements.txt
├── backend_gateway/
│   ├── main.py             # FastAPI gateway — routes requests to child services
│   ├── config.py           # Service URLs and timeout config
│   └── requirements.txt
├── clipcount_service/
│   ├── main.py             # FastAPI service
│   ├── inference.py        # CLIPCount density-map inference
│   └── requirements.txt
├── florence2_service/
│   ├── main.py             # FastAPI service
│   ├── inference.py        # Florence-2 phrase-grounding inference
│   └── requirements.txt
├── gdino_service/
│   ├── main.py             # FastAPI service (handles both gdino and gdino_clip)
│   ├── inference.py        # GroundingDINO + CLIP contrastive re-ranking
│   └── requirements.txt
├── shared/
│   └── schemas.py          # Pydantic request/response models
├── notebooks/              # Experiment notebooks
├── run_all.sh              # One-shot script to start all services
└── docrun.md               # Manual step-by-step run guide
```

## Requirements

- **GPU**: CUDA-capable GPU (tested on RTX 4090). Vast.ai PyTorch template recommended for cloud runs.
- **CUDA**: 12.8
- **Conda**: Anaconda or Miniconda

## Setup & Running

### Option A — Automated (one script)

```bash
bash run_all.sh
```

This creates five Conda environments (`env_clipcount_service`, `env_florence2_service`, `env_gdino_service`, `env_backend_gateway`, `env_frontend`), installs all dependencies, and starts every service. Press `Ctrl+C` to stop everything.

### Option B — Manual (recommended when debugging)

Each service runs in a separate terminal with its own Conda environment.

**1. ClipCount Service (port 8001)**

```bash
conda create -n clipcount_service python=3.12 -y
conda activate clipcount_service
cd clipcount_service
pip install -r requirements.txt
apt-get update && apt-get install -y libgl1   # Linux only
python main.py
```

**2. GDino Service (port 8003)**

```bash
conda create -n gdino_service python=3.12 -y
conda activate gdino_service
cd gdino_service
pip install -r requirements.txt
python main.py
```

**3. Florence2 Service (port 8002)**

```bash
conda create -n florence2_service python=3.12 -y
conda activate florence2_service
cd florence2_service
pip install -r requirements.txt
python main.py
```

> Note: `flash-attn` may fail to install on some systems. The service still works without it (slower attention).

**4. Backend Gateway (port 8000)**

```bash
conda create -n backend_gateway python=3.12 -y
conda activate backend_gateway
cd backend_gateway
pip install -r requirements.txt
python main.py
```

**5. Frontend (port 8501)**

```bash
conda create -n frontend python=3.12 -y
conda activate frontend
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed in the terminal (default: `http://localhost:8501`).

## Model Weights

Weights are downloaded automatically on first startup:

| Service | Model | Source |
|---|---|---|
| ClipCount | `clipcount_pretrained.ckpt` | Google Drive (auto via `gdown`) |
| ClipCount | CLIP-Count repo | GitHub (auto `git clone`) |
| Florence2 | `microsoft/Florence-2-large` | HuggingFace Hub (auto) |
| GDino | `groundingdino_swint_ogc.pth` | GitHub Releases (auto) |
| GDino | CLIP `ViT-B/32` | OpenAI (auto) |

## API Reference

### Gateway — `POST /predict`

```json
{
  "image_b64": "<base64-encoded JPEG or PNG>",
  "method": "clipcount | florence2 | gdino | gdino_clip",
  "object_name": "birds"
}
```

**Responses by method:**

`clipcount`
```json
{ "count": 42.5, "heatmap_b64": "...", "density_map_b64": "..." }
```

`florence2`
```json
{ "count": 5, "bboxes": [[x1,y1,x2,y2], ...], "labels": ["birds", ...] }
```

`gdino` / `gdino_clip`
```json
{ "count": 8, "bboxes": [...], "scores": [0.85, ...], "time_ms": 234.5, "clip_removed": 2 }
```

**Error codes:**

| Code | Meaning |
|---|---|
| 400 | Unknown method or malformed image |
| 503 | Child service unreachable |
| 504 | Child service timed out (default timeout: 120 s) |

## Service Ports

| Service | Port |
|---|---|
| Frontend | 8501 |
| Backend Gateway | 8000 |
| ClipCount Service | 8001 |
| Florence2 Service | 8002 |
| GDino Service | 8003 |

## Notebooks

Exploratory notebooks are in `notebooks/`:

- `ZSC_GDINO_CLIP.ipynb` — zero-shot counting with GDINO + CLIP
- `GDINO_Zeroshot.ipynb` — GroundingDINO standalone experiments
- `florence-2-raw.ipynb` — Florence-2 raw inference
- `clip_count_fsc147_eval_my_code_ver_2_main.ipynb` — CLIP-Count evaluation on FSC-147
