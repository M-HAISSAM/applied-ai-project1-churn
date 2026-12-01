# Project 2 API: Paediatric pneumonia triage (ResNet-18 + clinical note)

FastAPI service that serves my Week 6 chest X-ray model and adds Week 7-style text evidence from a clinical note.
Decision support only; a qualified doctor decides.

## How to run (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install fastapi uvicorn python-multipart pillow pytest httpx numpy
uvicorn app:app --reload
```
Open http://127.0.0.1:8000/docs and use "Try it out".

Settings (environment variables): `MODEL_PATH` (default `week6_model.pt`), `POSITIVE` (`PNEUMONIA`),
`THRESHOLD` (default **0.374**, chosen on validation in Week 6 for recall ≥ 0.95), `API_KEY` (optional).

## Endpoints
| Method | Path | Input | Output |
|---|---|---|---|
| GET | `/health` | none | status, model loaded, classes |
| POST | `/predict` | JPEG/PNG X-ray | label, probabilities, latency |
| POST | `/analyze` | X-ray + note (≤ 2,000 chars) | prediction, PII-masked note, fields, urgent terms, REFER/ROUTINE, reasons |

## Example calls
```
curl -X POST http://127.0.0.1:8000/predict -F "file=@sample.jpeg;type=image/jpeg"
{"label":"PNEUMONIA","probabilities":{"NORMAL":0.0067,"PNEUMONIA":0.9933},"latency_ms":203.7}

curl -X POST http://127.0.0.1:8000/analyze -F "file=@sample.jpeg;type=image/jpeg" -F "note=Cough and fever since Monday. Call 0300-1234567"
{"prediction":{"label":"PNEUMONIA","probabilities":{"NORMAL":0.0067,"PNEUMONIA":0.9933},"latency_ms":175.9},
 "note_masked":"Cough and fever since Monday. Call [PHONE]","fields":{},"urgent_terms":["fever","cough"],
 "decision":"REFER","reasons":["image: P(PNEUMONIA) = 0.99","note mentions: fever, cough"],
 "disclaimer":"Decision support only; a qualified human decides."}

curl -X POST http://127.0.0.1:8000/predict -F "file=@app.py;type=text/plain"
{"detail":"Upload a JPEG or PNG image"}      <- HTTP 415
```

## Tests
```
pytest -q test_api.py
........                                                                 [100%]
8 passed, 1 warning in 14.96s
```
The tests cover health, schema, **parity with the model called directly**, wrong type (415), too large (413),
corrupt image (400), missing file (422), and **no phone/CNIC digits anywhere in the /analyze response**.

## Latency benchmark
50 requests to `/predict`, 1 uvicorn worker, CPU only.

| Hardware | p50 | p95 | max | Throughput |
|---|---:|---:|---:|---:|
| Kaggle: Intel Xeon @ 2.00 GHz, 4 logical cores, 33.7 GB RAM | 46 ms | 59 ms | 82 ms | ~21 req/s |
| Laptop: Intel Core i7-6600U @ 2.60 GHz, 2 cores, 7.7 GB RAM, Windows | 133 ms | 152 ms | 333 ms | ~7 req/s |

On Kaggle the tests also passed: `8 passed in 4.78s`.

## Write it
- **Capacity (Little's law):** one worker handles one request at a time, so throughput ≈ 1 / p50 = 1 / 0.133 s ≈ **7.5 requests/s**.
  Per day: 7.5 × 86,400 s ≈ **650,000 requests/day** in theory. Using the measured mean (7.1/s) it is ~613,000/day.
  Real traffic is uneven, so planning for peaks (e.g. 5× average) gives ~120,000 evenly-spread requests/day per worker.
- **p50 vs p95:** 133 ms vs 152 ms, a tight spread, so latency is stable. The 333 ms max is the first (cold) request.
- **Bad input beyond the tests:** I sent the real X-ray but declared it as `application/pdf`. The API returned
  **415 "Upload a JPEG or PNG image"**, a clear client error with no stack trace. The content type is checked before the file is read.

## Check your understanding
1. **PDF to /predict:** **415 Unsupported Media Type**. The client sent the wrong kind of file; that is the client's mistake, not a server failure. A 500 would wrongly signal a bug and hide the reason from the user.
2. **Model in lifespan:** loading the 45 MB model takes much longer than one prediction. Loading it once at startup keeps every request fast and the memory use constant; loading it per request would add that cost to every call.
3. **p50 40 ms, p95 400 ms:** most requests are fast, but 1 in 20 is 10× slower, a long tail. I would check for blocking code on the event loop, very large images, cold starts, garbage collection, and CPU contention from other processes or too many concurrent requests.
4. **Workers:** 500,000 / 86,400 s ≈ 5.8 req/s average; peak = 5 × 5.8 ≈ 29 req/s; 29 / 25 = 1.16 → **2 workers** (round up, ideally plus one spare).
5. **Inference in async def:** async endpoints run on one event loop. A CPU-heavy model call blocks that loop, so no other request (even `/health`) can be served until it finishes. `run_in_threadpool` moves it off the loop.
6. **4-person team:** n(n − 1)/2 = 4 × 3 / 2 = **6 channels**.
