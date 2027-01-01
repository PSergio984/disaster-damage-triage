# Capstone Core Implementation Plan

**Goal:** A tested image model that ranks aerial photos by likely serious damage, served by a small API, reproducible from a clean clone.

**Architecture:** One shared package (`damage/`) holds the labels, score rule, photo preparation and disaster groups. Training and serving both use it. Training exports one ONNX file that takes raw pixels and returns 12 probabilities, so the service needs no PyTorch.

**Tech stack:** Python 3.13, uv, PyTorch + timm (training), ONNX Runtime + FastAPI + Pillow (service), Docker, Render.

**Spec:** the closed tickets on the [map](https://github.com/PSergio984/disaster-damage-triage/issues/1).

## Global constraints

- All code and text are new. Nothing copied from other projects.
- Never read a label file whose name contains `train_full`: it includes the test photos.
- The test set is scored once per final model, after all choices are made.
- Training ends by 3 January 2027, 16:00 UTC. Submittable core by 4 January 2027, 04:00 UTC.
- Work happens on branches. Nothing merges to `main` without the owner's approval.
- Publishing the dataset copy, or anything needing a payment card, needs the owner's approval.
- Expected values in tests are written by hand, never computed by the code under test.

## Files

| File | Job |
|---|---|
| `damage/labels.py` | 12 labels, 3 serious labels, score rule |
| `damage/photo.py` | Photo to model input, GPS location |
| `damage/groups.py` | Photo to disaster, disasters to folds |
| `prepare_data.py` | Archive to `data/photos/` and `data/photos.csv` |
| `train.py` | Train, log, export ONNX, score the test set |
| `predict.py` | API |
| `notebook.ipynb` | EDA, tuning results, error analysis |
| `Dockerfile`, `render.yaml` | Container and deployment |

## Interfaces

- `damage.labels`: `LABELS: tuple[str, ...]` (12), `SERIOUS: tuple[str, ...]` (3), `review_score(probabilities) -> tuple[float, str]`
- `damage.photo`: `fit(image, width, height) -> uint8 array (height, width, 3)`, `location(image) -> {"lat", "lon"} | None`
- `damage.groups`: `folder_of(url) -> str`, `needs_date(url) -> bool`, `group_of(url, taken: date | None) -> str | None`, `assign_folds(photos, serious) -> dict[str, int]` with folds 1 to 3
- `data/photos.csv` columns: `photo` (path inside `data/photos/`), `url`, `split` (`dev` or `test`), `group`, `fold` (1 to 3, empty for test), `lat`, `lon`, then the 12 labels as 0 or 1
- ONNX model: input `photo`, uint8, shape (1, height, width, 3), RGB. Output `probabilities`, float32, shape (1, 12), in `LABELS` order. Normalisation and sigmoid are inside the model. Width and height are read from the model.
- Metadata inside the ONNX file: `model_version`
- `models/model.onnx`: the hosted model, committed to git

## Tasks

### Task 1: Shared foundation
- [ ] AC-1: Training and service import the same labels, score rule and photo preparation.
      ↳ Source: "How do we split and check the build?"
      ↳ Intent: stop training and serving from quietly treating photos differently
- [ ] AC-2: The score is the highest of the three serious labels, and says which one.
      ↳ Source: "What counts as serious damage?"
      ↳ Intent: a photo with only a tall tree probability must not jump the queue

### Task 2: Data
- [ ] AC-3: 8,882 dev and 1,049 test photos, no repeated URL, no disaster in two folds or in both splits. The script stops if this is not true.
      ↳ Source: "How do LADI v2 photos group into disasters?", "How do we measure success?"
      ↳ Intent: leaked photos would make every score look better than it is
- [ ] AC-4: Copies are at most 768 px on the longest side and keep GPS and photo credit.
      ↳ Source: "Which models and tuning runs do we commit to?", "How will reviewers get the data?"
      ↳ Intent: 672 px training input, a small download, and the licence's credit rule

### Task 3: Training
- [ ] AC-5: Runs in the order on the models ticket, each logged to `results/runs.csv`.
      ↳ Source: "Which models and tuning runs do we commit to?", rubric: model training
      ↳ Intent: a reviewer can see what was tuned and why the winner won
- [ ] AC-6: The ONNX model matches PyTorch within 0.001 on the same photos.
      ↳ Source: "How do we split and check the build?"
      ↳ Intent: the hosted model must be the model we tested
- [ ] AC-7: Test results show the headline, its 95% range, random order, the simple model and MIT's reference model.
      ↳ Source: "How do we measure success?"
      ↳ Intent: 41 serious photos are too few to report a bare number

### Task 4: Service and container
- [ ] AC-8: `POST /predict` and `GET /health` match the API ticket, including every error.
      ↳ Source: "What does the prediction API accept and return?"
      ↳ Intent: a bad upload gives a clear message, not a crash
- [ ] AC-9: With 512 MB and 0.1 CPU, a 24-megapixel photo stays under 400 MB.
      ↳ Source: "Which host do we deploy to?"
      ↳ Intent: the free host kills the service when memory runs out

### Task 5: Notebook
- [ ] AC-10: Runs top to bottom from a clean clone with the data in place, and covers label counts, photos per disaster, image content, the split, tuning results and the worst errors.
      ↳ Source: rubric: EDA and reproducibility
      ↳ Intent: reviewers give 0 when a notebook does not run

### Task 6: Integration
- [ ] AC-11: From a clean clone, following only the README: install, get data, run the notebook, train briefly, build, start, predict.
      ↳ Source: rubric: reproducibility, dependencies, containerization
      ↳ Intent: a missing step costs points we already earned

The review page waits for its own ticket and is not in this plan.

## Review focus

- A photo with an orientation tag is rotated before scoring (Task 1).
- A greyscale or CMYK JPEG works (Task 1).
- GPS of 0, 0 or out of range gives no location (Task 1).
- A PNG renamed to `.jpg` is refused (Task 4).
- Two photos sent at once are handled one at a time without failing (Task 4).
