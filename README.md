# Disaster Damage Triage

Sorts aerial disaster photos by how likely they are to show serious damage, so the people reviewing them can start with the worst.

<!-- TODO after deployment: live link and screenshot -->

## The problem

After a storm, flood or wildfire, aircraft bring back far more photos than a team can check quickly. Most show nothing urgent. Checked in the order they arrive, the photo of a flooded street may come up hours late.

This project gives every photo a **review score** and puts the highest first. It is meant for an analyst who has time for only some of the photos. The model decides the order, and a person still decides what the photo shows.

A photo counts as **serious damage** when it shows at least one of these:

- a building with minor damage or worse
- a flooded building or other structure
- a damaged road

This is a definition made for this project, not an official one.

## Results

<!-- TODO after training: results table from results/test.json -->

The test photos are from 2023, from disasters the model never saw in training. They were scored once, after all choices were made. Only 41 of them show serious damage, so small differences between models mean little.

The full story is in [`notebook.ipynb`](notebook.ipynb): the data, the tuning, and the photos the model gets wrong.

## Data

[LADI v2](https://huggingface.co/datasets/MITLL/LADI-v2-dataset) by MIT Lincoln Laboratory: aerial photos taken by the US Civil Air Patrol, labelled by trained volunteers, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Part | Photos | Serious | Years |
|---|---|---|---|
| Training and validation | 8,882 | 1,142 (12.9%) | 2015 to 2022 |
| Test | 1,049 | 41 (3.9%) | 2023 |

Photos from one disaster look alike, so each disaster is kept whole in one of three folds. `prepare_data.py` stops if a disaster ends up on two sides.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs Python 3.13 and every package at the locked version.

### 1. Install

```bash
git clone https://github.com/PSergio984/disaster-damage-triage.git
cd disaster-damage-triage
uv sync --group train
```

This creates a virtual environment in `.venv`. Commands below use `uv run`, which picks it up by itself. To activate it instead:

```bash
source .venv/bin/activate        # Linux and macOS
.venv\Scripts\activate           # Windows
```

To run only the service, `uv sync` is enough and skips several GB of training packages.

### 2. Start the service

The trained model is in the repository, so this works without the data:

```bash
uv run uvicorn predict:app --port 8000
```

Open http://localhost:8000 and choose **Try sample photos**. Or send one photo:

```bash
curl -F "file=@static/samples/4.jpg" http://localhost:8000/predict
```

The answer has the score, the label behind it, all 12 label probabilities and where the aircraft was. API docs are at http://localhost:8000/docs.

### 3. Get the data

```bash
uv run python prepare_data.py
```

This downloads the official archive (3.49 GB) and writes smaller copies (about 1 GB) to `data/`. Allow about 10 GB of free space, or 15 GB for training. Run the command again if the download is cut off: it continues where it stopped.

### 4. Run the notebook

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

### 5. Train

A short run, to see that training works:

```bash
uv run python train.py tune --lr 0.0001 --max-epochs 1 --runs data/try.csv
```

All tuning runs, then the final models (a few hours on a GPU with 12 GB):

```bash
uv run python -m scripts.tune
uv run python -m scripts.final
```

Finished runs are kept in `results/runs.csv` and skipped. To repeat everything, delete that file and `models/model.onnx` first. The stop time in `scripts/tune.py` has passed, so also add `--stop-at 2030-01-01T00:00+00:00`.

### 6. Run the tests

```bash
uv run pytest
node --test tests/
```

## Docker

```bash
docker build -t disaster-damage-triage .
docker run --rm -p 8000:8000 disaster-damage-triage
```

Then open http://localhost:8000. `bash scripts/check_container.sh` checks that the service fits a host with 512 MB of memory and a tenth of a processor.

## Deploy

The service runs on [Render](https://render.com)'s free plan, described in [`render.yaml`](render.yaml):

1. Fork this repository.
2. In Render, choose **New**, then **Blueprint**, and pick your fork.
3. Choose **Apply**. Render builds the Dockerfile and checks `/health`.

A free service sleeps after 15 minutes without visitors. The next visit wakes it, which takes about a minute.

## How it works

| File | What it does |
|---|---|
| `damage/` | Labels, score rule, photo preparation and disaster groups, shared by training and the service |
| `prepare_data.py` | Downloads, shrinks, groups and checks the photos |
| `train.py`, `training/` | Tuning, final training, export and test scoring |
| `scripts/` | All tuning runs in order, final training, MIT's model, container check |
| `predict.py`, `static/` | The API and the review page |

The network predicts all 12 LADI labels, and the review score is the highest of the three serious ones. The exported model takes raw pixels and returns probabilities, so the service needs only ONNX Runtime and no PyTorch.

## Limits

- It can miss damage. Use it to choose an order, not to skip photos.
- All photos are from the United States, taken from small aircraft. Other places and satellite photos are untested.
- There is no label for fire, so burnt land counts only when buildings or roads are labelled as damaged.
- The location is the aircraft's position, not the exact place in the photo.

## Credits

Photos and labels: MIT Lincoln Laboratory and the Civil Air Patrol, LADI v2, CC BY 4.0. The sample photos in `static/samples` are resized copies. Made as Capstone 1 for [Machine Learning Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp).
