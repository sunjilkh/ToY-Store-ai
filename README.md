# ToyStep AI Backend (Phase 1)

FastAPI foundation for a high-trust toy advisory system using local Ollama models.

## Implemented

- FastAPI app entrypoint with lifespan startup and graceful shutdown.
- AI inference concurrency middleware limited to 2 simultaneous requests.
- Ollama client wrapper with:
  - Streaming chat calls
  - Non-streaming chat calls
  - Embedding calls
  - Keep-alive support via `OLLAMA_KEEP_ALIVE`
  - Warmup helper for cold-start buffering
- SQLAlchemy SQLite setup and `Toy` ORM model.
- App-layer vector retrieval with NumPy cosine similarity and startup-loaded `.npy` index artifacts.
- Streaming consultant chat endpoint with developmental consultant persona prompt.
- Gift finder endpoint that retrieves top toy matches and uses phi4-mini for structured reasoning.
- Developmental reasoning card endpoint with strict schema validation and fallback safety copy.
- Product comparison endpoint with deterministic play-life, skill-acquisition, and safety-durability metrics.
- Multimodal image matching endpoint using describe-then-search flow.
- Health endpoint.

## Project Layout

- `app/main.py` - App bootstrap, middleware, startup warmup.
- `app/services/ollama_client.py` - Local Ollama bridge.
- `app/services/search_service.py` - Embedding retrieval and top-k similarity search.
- `app/services/index_store.py` - `.npy` / metadata artifact persistence for fast startup loading.
- `app/services/reasoning_service.py` - phi4-mini reasoning generation with schema validation.
- `app/services/reasoning_card_service.py` - Growth ROI card generation with pydantic-core validation fallback.
- `app/services/comparison_service.py` - Deterministic toy comparison metrics + model-enhanced summary.
- `app/services/vision_service.py` - Image attribute extraction and query shaping.
- `app/models/toy.py` - Toy schema.
- `app/api/routes/chat.py` - Streaming consultant endpoint.
- `app/api/routes/gift_finder.py` - Gift finder endpoint.
- `app/api/routes/reasoning.py` - Developmental reasoning cards.
- `app/api/routes/compare.py` - Product comparison.
- `app/api/routes/vision.py` - Image matching endpoint.
- `app/api/routes/health.py` - Health endpoint.
- `app/core/config.py` - Runtime settings.
- `app/core/concurrency.py` - Inference throttle middleware.
- `scripts/seed_toys.py` - Seed sample toy inventory.
- `scripts/build_index.py` - Build app-layer embedding index artifacts.

## Setup

1. Install dependencies:

```powershell
c:/Users/sunzi/Downloads/toy-store-ai/.venv/Scripts/python.exe -m pip install -r requirements.txt
```

2. Configure environment variables (optional):

- Copy values from `.env.example` to your environment.

3. Run the API:

```powershell
c:/Users/sunzi/Downloads/toy-store-ai/.venv/Scripts/python.exe -m uvicorn app.main:app --reload
```

4. Optional data setup for gift finder:

```powershell
c:/Users/sunzi/Downloads/toy-store-ai/.venv/Scripts/python.exe scripts/seed_toys.py
c:/Users/sunzi/Downloads/toy-store-ai/.venv/Scripts/python.exe scripts/build_index.py
```

5. Run the full validation suite:

```powershell
c:/Users/sunzi/Downloads/toy-store-ai/.venv/Scripts/python.exe full_system_check.py --base-url http://127.0.0.1:8000
```

- Validation report output: `results_report.md`

## Endpoints

- `GET /` - Service message
- `GET /api/health` - Health and AI slot visibility
- `POST /api/chat/consult/stream` - Streaming developmental consultant chat
- `POST /api/gift-finder/match` - Natural-language profile to top toy matches with structured reasoning
- `POST /api/reasoning/card` - Developmental reasoning card for one toy
- `POST /api/compare/toys` - Compare exactly 3 toys on value and safety dimensions
- `POST /api/vision/match-image` - Upload image and receive matched products from describe-then-search

## Notes

- Startup includes cold-start warmup calls for chat, reasoning, and embedding models.
- Warmup failures are logged as warnings and do not stop API boot.
- Gift-finder retrieval uses in-memory NumPy cosine search from disk artifacts under `data/index`.
- Reasoning cards are schema-validated and fall back to standard descriptions if model JSON is invalid.
- Vision matching uses AI attribute extraction plus search-service retrieval instead of raw image similarity.
