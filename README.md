# Devanagari Handwritten Character Recognition
### From classic machine learning to ResNets: what actually makes a handwriting classifier generalise?

Deep Learning course project. We classify 32×32 images of handwritten Devanagari characters (36 consonants + 10 digits = 46 classes) and climb a **ladder of models**, from least squares to a residual network. Each rung and each ablation is tied to a chapter of the syllabus (Bishop Ch 1–5, Prince Ch 5–11).

## Dataset
**Devanagari Handwritten Character Dataset (DHCD)**, UCI Machine Learning Repository (id 389).
92,000 grayscale 32×32 PNGs, 2,000 per class, official 85% / 15% train/test split.
It is downloaded automatically by notebook 01 (~50 MB) into `data/`.

## Setup (macOS, Apple Silicon)
```bash
cd devanagari-dl-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
PyTorch uses the Mac GPU automatically (`device: mps` is printed at the top of each notebook).

**If the download fails** (for example an SSL certificate error): download the zip from the UCI dataset page in your browser, unzip it into `data/`, and run notebook 01 again. The code finds the `Train/` and `Test/` folders on its own.

## Run order
| Notebook | What it does | Time on M3 (approx.) |
|---|---|---|
| `01_data_and_preprocessing.ipynb` | download, explore, stratified split, sampling demo, preprocessing, augmentation preview | 2 min |
| `02_classic_ml_baselines.ipynb` | PCA, least squares, Gaussian Naive Bayes, logistic regression, complexity and ridge curves | 3–5 min |
| `03_deep_models.ipynb` | MLP → plain CNN → regularised CNN → ResNet-20, test results, model ladder, failure analysis, entropy / reject option, saves best model | 12–20 min |
| `04_ablations.ipynb` | 7 ablations (A1–A7) | 45–60 min |

Run them **in order**: 03 reads the classic results from 02. Figures go to `results/figures/` and numbers to `results/*.json`, ready for the report and slides.

`QUICK_RUN = True` (top cell) runs everything on a few images for 1–2 epochs, only to check that the code works. Keep it `False` for real results.

## Models
| ID | Model | Syllabus |
|---|---|---|
| — | Least squares (1-of-K, ridge) on PCA features | Bishop Ch 4–5 |
| — | Gaussian Naive Bayes (generative) | Bishop Ch 3, 5 |
| — | Softmax logistic regression (discriminative) | Bishop Ch 3, 5 |
| M1 | MLP 1024-512-256-46 (baseline) | Prince Ch 3–4 |
| M2 | Plain CNN | Prince Ch 10 |
| M3 | Regularised CNN (BN, dropout, weight decay, augmentation) | Prince Ch 9–10 |
| M4 | ResNet-20 | Prince Ch 11 |

Shared deep recipe: cross-entropy loss, Adam (lr 1e-3), cosine schedule, batch 128, 15 epochs, He initialisation, best-validation checkpoint (early stopping, patience 5), seed 42.

## Ablations
| ID | Question | Syllabus |
|---|---|---|
| A1 | Raw vs [0,1] vs standardised inputs | Bishop Ch 1 |
| A2 | Stratified vs random sampling with little data (3 seeds) | Bishop Ch 1 |
| A3 | SGD vs momentum vs Adam | Prince Ch 6 |
| A4 | Small vs default vs He initialisation (gradient norms + training) | Prince Ch 7 |
| A5 | None / L2 / dropout / augmentation / batch norm / all, with 50 images per class (3 seeds) | Bishop Ch 1, 4; Prince Ch 9 |
| A6 | Training-set size vs generalisation gap | Bishop Ch 4; Prince Ch 8 |
| A7 | Plain vs residual at 20 and 44 layers | Prince Ch 11 |

## Project layout
```
src/            shared code (config, data, models, training, classic models, evaluation)
notebooks/      01–04, run in order
results/        figures/*.png and *.json produced by the notebooks
models/         best_model.pt + best_model.json (used by the web UI)
data/           dataset (downloaded, not committed)
```

## Reproducibility
Fixed seeds, a fixed stratified split (seed 42), training-set-only normalisation statistics, and an official test set that is used only once, at the end of notebook 03.

## Web UI
After notebook 03 has saved `models/best_model.pt`:
```bash
pip install flask          # once
python webapp/app.py
```
Open **http://127.0.0.1:5050**. Draw a character (with its top line), upload a photo of one, or click **Random test image**. The page shows the top-5 predictions, the 32×32 image the network actually sees, and the predictive entropy, with a "not sure" warning above the threshold (reject option).
