# Isolation Forest Explorer

An interactive anomaly-detection tool. Upload a CSV (or pick an example), move the sliders, and
watch the flagged points update instantly in a Plotly scatter plot. Backend: Flask + scikit-learn
`IsolationForest`. Frontend: plain HTML/JS + Plotly.js (no build step).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                          # http://127.0.0.1:5000
pytest                                                 # 14 tests
```

The first example loads automatically. Try it:

1. **Two clusters + outliers**: leave the sliders alone. At about 3% (the true share of outliers) the tool reports high precision and recall against the known `is_outlier` column.
2. Drag **Expected share of anomalies** to 20%. Flagged points spill into the cluster edges and precision drops, because this slider moves the cut-off, not the scores.
3. Open **Card transactions**, set the X axis to `amount_usd` and Y to `hour_of_day`: the fraud cluster sits at large amounts in the early hours.
4. Set **Number of trees** to 10, then 300. With few trees, scores are noisy and the top-ranked rows change between runs.

## How to use

| Control | Effect |
|---|---|
| Data | Upload a CSV (≤ 5 MB, ≤ 50,000 rows) or drop it on the box. Non-numeric columns are ignored; rows with missing values in the chosen features are skipped and reported |
| Expected share of anomalies (`contamination`) | Share of rows flagged (0.5% to 50%). "Let the model decide" uses the standard 0.5 score threshold |
| Number of trees (`n_estimators`) | 10 to 500. More trees give more stable scores |
| Features | Which numeric columns the model uses |
| Known anomaly column | Optional 0/1 column; shows precision and recall so you can see how settings affect accuracy |
| X / Y / Colour | Plot any feature, the row number or the anomaly score; colour by class or by score |

Anomaly score: closer to 1 means the point was isolated in fewer random splits (more anomalous);
about 0.5 or below means it looks normal. The dotted line in the histogram is the cut-off.

## API

| Endpoint | Description |
|---|---|
| `POST /api/upload` | multipart field `file`. Returns `dataset_id`, columns, ignored columns and the numeric data |
| `GET /api/examples`, `POST /api/examples/<id>` | list / load the bundled datasets |
| `POST /api/detect` | JSON `{dataset_id, features, contamination (0-0.5 or "auto"), n_estimators, label_column?}`. Returns `scores`, `labels` (1 = anomaly), `threshold`, counts and optional `metrics` |
| `GET /healthz` | health check |

```bash
curl -F file=@examples/sensor_readings.csv localhost:5000/api/upload        # note the dataset_id
curl -X POST localhost:5000/api/detect -H 'Content-Type: application/json' \
  -d '{"dataset_id":"<id>","features":["temperature_c","pressure_kpa"],"contamination":0.03,"n_estimators":100}'
```

## Project layout

```
app.py                 Flask routes, validation, dataset cache
anomaly.py             Isolation Forest + metrics (no Flask dependency)
static/                index.html, style.css, app.js (Plotly.js loaded from cdn.plot.ly)
examples/              three CSVs; regenerate with `python generate_examples.py`
tests/test_app.py      API and algorithm tests
Procfile, Dockerfile, render.yaml   deployment
```

Design notes: the server caches each uploaded dataset (20 most recent) so slider moves only send
a small JSON request. If the cache entry has expired the page re-uploads automatically. Slider
changes are debounced (250 ms) and stale responses are discarded. Because the cache lives in
process memory, the app is run with **one gunicorn worker and several threads**.

## Deployment

### Render (free tier, easiest)
1. Push this folder to a GitHub repository.
2. On [render.com](https://render.com): **New → Blueprint** and select the repo (it reads `render.yaml`), or **New → Web Service** with build command `pip install -r requirements.txt` and start command `gunicorn --workers 1 --threads 4 --timeout 60 --bind 0.0.0.0:$PORT app:app`.
3. Deploy. The public URL appears on the service page; `/healthz` is the health check.

### Heroku / Railway
The `Procfile` is picked up automatically: `heroku create && git push heroku main`, or connect the repo in Railway.

### Docker / Google Cloud Run
```bash
docker build -t iforest .
docker run -p 8080:8080 iforest                       # http://localhost:8080
gcloud run deploy iforest --source . --allow-unauthenticated --max-instances 1
```
Keep a single instance (`--max-instances 1`) for the same in-memory-cache reason as above. If you
scale out, the client's automatic re-upload keeps the app working, just less efficiently.

## Limitations

- Isolation Forest is unsupervised: "anomaly" means "rare and easy to isolate", which may not match what matters in your domain. Use the known-anomaly column to check.
- Very high-dimensional or categorical data needs preprocessing first (only numeric columns are used).
- Uploaded files are kept in memory only and are discarded when the server restarts.