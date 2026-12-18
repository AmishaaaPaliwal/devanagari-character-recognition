# Devanagari Handwritten Character Recognition
### From classic machine learning to ResNets: what actually makes a handwriting classifier generalise?

A deep learning course project. We classify 32×32 images of handwritten Devanagari characters (36 consonants + 10 digits = **46 classes**) and climb a ladder of seven models, from least squares to a residual network. Seven controlled ablations show *why* each design choice matters, and a web demo lets you draw a character and see the prediction with an uncertainty estimate.

Built as a Deep Learning course project at LNMIIT Jaipur · **Author:** Amisha Paliwal ·  **Live demo:** https://devanagari-character-recognition.onrender.com/

## Results at a glance

| Model | Test accuracy |
|---|---|
| Least squares (PCA-100 features) | 56.9% |
| Gaussian Naive Bayes | 68.2% |
| Softmax logistic regression | 73.4% |
| M1 MLP (1024-512-256) | 95.58% |
| M2 Plain CNN | 98.89% |
| M3 Regularised CNN (BN, dropout, weight decay, augmentation) | 99.21% |
| **M4 ResNet-20 (275k parameters)** | **99.62%** (52 errors on 13,800 images, macro F1 0.996) |

![Model ladder](results/figures/03_model_ladder.png)

**Reject option.** The network reports its predictive entropy H = −Σ pₖ ln pₖ. Declining the 5% most uncertain images lifts accuracy from 99.62% to 99.96%; declining 25% gives 100%.

![Reject curve](results/figures/03_reject_curve.png)

### Ablations (what we learned)
| ID | Question | Finding |
|---|---|---|
| A1 | Input scaling | Raw 0–255 inputs diverged; [0,1] reached 66.6%; standardised reached 73.8% (validation) |
| A2 | Stratified vs random sampling, little data | Stratified 61.9% vs random 57.2%; worst-class accuracy 19.4% vs 0.2% |
| A3 | Optimiser | SGD 96.9%, momentum 97.1%, Adam 98.3% |
| A4 | Initialisation | Small and PyTorch-default init stayed at chance (2.2%); He init reached 93.8% |
| A5 | Regularisation (50 images/class) | None 85.8%, L2 85.6%, batch norm 88.2%, dropout 90.8%, augmentation 91.8%, all together 87.4% |
| A6 | Training-set size | 70.2% → 93.2% → 97.3% → 98.9% for 10 / 50 / 200 / 1,530 images per class |
| A7 | Depth, plain vs residual | Plain-20 98.5%, Plain-44 96.4% (degrades), ResNet-20 98.7%, ResNet-44 98.7% |

A4 shows why initialisation matters: with a bad scale the gradients vanish before they reach early layers.

![Gradient norms by initialisation](results/figures/04_A4_grad_norms.png)

A5 shows why regularisation helps most when data is scarce.

![Regularisation ablation](results/figures/04_A5_regularisation.png)

A6 shows how the generalisation gap closes as data grows.

![Data size](results/figures/04_A6_data_size.png)

Per-class results show where the model struggles (weakest F1: *va* 0.982, *ba* 0.980, *gha* 0.989, *dha* 0.990).

![Per-class accuracy](results/figures/03_per_class_accuracy.png)

## Dataset
**Devanagari Handwritten Character Dataset (DHCD)**, UCI Machine Learning Repository (id 389): 92,000 grayscale 32×32 PNGs, 2,000 per class. Official split: 78,200 train / 13,800 test. We take a stratified 90/10 validation split of the training set (seed 42): 70,380 train, 7,820 validation, 13,800 test.

The dataset is **not** stored in this repo. Download the zip from the UCI page, save it as `data/dhcd.zip`, and notebook 01 does the rest (or let it download automatically).

## Method
- **Preprocessing:** standardisation x′ = (x/255 − μ)/σ with μ and σ from the training split only.
- **Augmentation:** rotation up to ±10°, scale 0.9–1.1, shift up to ±8%. No flips, because a mirrored character is a different character.
- **Shared recipe for all deep models:** cross-entropy loss, Adam (lr 1e-3), cosine schedule, batch size 128, 15 epochs, He initialisation, early stopping on validation accuracy (patience 5), seed 42.
- **Classic baselines** use 100 PCA components; least squares uses 1-of-K targets with a ridge term.
- **Test set** is used once, at the end of notebook 03.

## Models and ablations: syllabus mapping
Bishop & Bishop, *Deep Learning: Foundations and Concepts*, Ch 1–5; Prince, *Understanding Deep Learning*, Ch 5–11.

| Model | Syllabus |
|---|---|
| Least squares, Gaussian Naive Bayes, logistic regression | Bishop Ch 4–5 |
| M1 MLP | Prince Ch 3–4 |
| M2 Plain CNN | Prince Ch 10 |
| M3 Regularised CNN | Prince Ch 9–10 |
| M4 ResNet-20 | Prince Ch 11 |
| A1 · A2 · A3 · A4 · A5 · A6 · A7 | Bishop Ch 1 · Bishop Ch 1 · Prince Ch 6 · Prince Ch 7 · Bishop Ch 1, 4 and Prince Ch 9 · Bishop Ch 4 and Prince Ch 8 · Prince Ch 11 |

## Setup (macOS, Apple Silicon)
```bash
git clone https://github.com/AmishaaaPaliwal/devanagari-character-recognition.git
cd devanagari-character-recognition
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
PyTorch uses the Mac GPU automatically (`device: mps` is printed at the top of each notebook).

## Run order
| Notebook | What it does | Time on M3 (approx.) |
|---|---|---|
| `01_data_and_preprocessing.ipynb` | download, explore, stratified split, sampling demo, preprocessing, augmentation preview | 2 min |
| `02_classic_ml_baselines.ipynb` | PCA, least squares, Gaussian Naive Bayes, logistic regression, complexity and ridge curves | 3–5 min |
| `03_deep_models.ipynb` | MLP → plain CNN → regularised CNN → ResNet-20, test results, failure analysis, entropy and reject option, saves the best model | 12–20 min |
| `04_ablations.ipynb` | seven ablations (A1–A7) | 45–60 min |

Run them in order: 03 reads the classic results from 02. Figures go to `results/figures/`, numbers to `results/*.json`. Set `QUICK_RUN = True` in the top cell for a fast code check; keep it `False` for real results.

## Web demo
```bash
python webapp/app.py
```
Open **http://127.0.0.1:5050**. Draw a character (including its top line), upload a photo, click **Random test image**, or press **Try a scribble** to watch the model refuse to guess. The page shows:
- the top-5 predictions and the softmax probability over all 46 classes,
- the 32×32 image the network actually sees,
- a **gradient saliency map** (which pixels drove the decision),
- the predictive entropy, with an *abstain* decision above a threshold,
- the model ladder, the accuracy-vs-coverage table and an honest-limits panel.

Drawn characters differ from the scanned training data (distribution shift), so the demo uses a looser entropy threshold (0.7 nats) than the one tuned on the test set, and accuracy on mouse drawings will be lower than 99.62%.

## Deploying the demo
Only the trained model (`models/best_model.pt` and `.json`) and `src/` are needed, not the dataset. Use `requirements-deploy.txt` (CPU-only PyTorch).
- **Render:** New → Blueprint → select this repo (uses `render.yaml`).
- **Hugging Face Spaces:** create a Space with the **Docker** SDK and push this repo (uses `Dockerfile`, port 7860).
- To enable the *Random test image* button without shipping the dataset, run `python scripts/make_demo_samples.py` once and commit `webapp/demo_samples.npz` (about 300 KB).

## Project layout
```
src/            config, data, models, training, classic models, evaluation
notebooks/      01–04, run in order
scripts/        make_demo_samples.py
webapp/         Flask app (app.py, templates/index.html)
results/        figures/*.png and *.json produced by the notebooks
models/         best_model.pt + best_model.json (used by the web demo)
data/           dataset (downloaded, not committed)
```

## Reproducibility
Fixed seeds, a fixed stratified split (seed 42), training-set-only normalisation statistics, and a test set used once at the end.

## Limitations
- Covers only the 46 DHCD classes: no words, sentences or other scripts.
- Trained on clean scanned characters; accuracy on freehand drawings is lower.
- Results are from a single training run per model (ablations A2 and A5 average 3 seeds).
