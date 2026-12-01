# Applied AI Project 1: Customer Churn

**Student:** Muhammad Haissam  
**University:** Quaid-i-Azam University, Islamabad  
**Department:** Electronics

This repository contains my work for Weeks 1–4 of Applied AI Project 1. The project starts by exploring customer churn data, then moves into building, improving, and deploying prediction models.

## Week 1

### Exploratory Data Analysis

For Week 1, I explored customer details, subscribed services, and billing information to identify patterns associated with churn.

**Notebook:** [week1-eda.ipynb](week1-eda.ipynb)

### Dataset

- Source: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Customer records: 7,043
- Columns: 21, including customer ID and churn status
- Target column: `Churn`, where Yes means the customer left and No means they stayed

### Data Quality

`TotalCharges` was stored as text. Converting it to numbers revealed 11 missing values, all belonging to customers with zero months of tenure.

I retained these records in the main dataset and excluded them from the total-charges plots. Correlations were calculated using available values for each pair of fields.

There were no duplicate rows or duplicate customer IDs.

### Analysis Completed

The notebook includes a numerical summary, missing-value checks, churn counts, and seven visualization groups:

1. Customer tenure
2. Monthly charges
3. Total charges
4. Contract type
5. Internet service
6. Payment method
7. Correlation heatmap

### Main Findings

- **26.54% of customers churned:** 1,869 left, while 5,174 stayed.
- Customers who churned had a median tenure of **10 months**, compared with **38 months** for customers who stayed.
- Median monthly charges were **$79.65** for churners and **$64.43** for stayers.
- Month-to-month contracts had a churn rate of **42.71%**, compared with **11.27%** for one-year contracts and **2.83%** for two-year contracts.
- Fiber optic customers had a churn rate of **41.89%**, compared with **18.96%** for DSL customers.
- Electronic check users had the highest churn rate among payment methods at **45.29%**.

These results describe associations in this dataset. They do not establish why individual customers left.

### Tools Used

Python, Pandas, NumPy, Matplotlib, and Seaborn. The notebook was developed and run on Kaggle.

### Running the Notebook

1. Download `week1-eda.ipynb` and import it into Kaggle.
2. Attach the Telco Customer Churn dataset published by BlastChar.
3. Check that `dataset_path` matches the attached CSV's location.
4. Run the notebook from top to bottom.

### Next Steps

In Week 2, I will test how well these customer characteristics predict churn and compare machine learning models. I will also examine how model evaluation changes when the two churn classes have unequal sizes.
## Week 2

### Building and Evaluating Machine Learning Models

In Week 2, I built and evaluated several machine learning models to predict customer churn using the Telco Customer Churn dataset.

The dataset contained 7,043 customers and 21 original columns. After preprocessing and one-hot encoding, the feature table contained 30 columns. The data was divided into 5,634 training records and 1,409 testing records. The churn rate was 26.54% in both sets.

I first created a majority-class baseline. It achieved 73.46% accuracy but had 0% churn recall because it predicted that every customer would stay.

The main models produced these results:

| Model | Accuracy | Churn Precision | Churn Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.807 | 0.658 | 0.567 | 0.609 | 0.842 |
| Balanced Logistic Regression | 0.740 | 0.507 | 0.786 | 0.616 | 0.841 |
| Decision Tree | 0.796 | 0.634 | 0.545 | 0.586 | 0.827 |
| Random Forest | 0.806 | 0.672 | 0.527 | 0.591 | 0.843 |

The random forest achieved the highest ROC-AUC at 0.843, while logistic regression was easier to interpret. The balanced logistic regression detected more churners, increasing recall from 0.567 to 0.786, but its precision decreased because it produced more false alarms.



## Week 3: Model Optimization and Unsupervised Learning

In Week 3, I studied how much model performance can change because of random train-validation splits. Using 20 different random seeds, Logistic Regression accuracy ranged from 0.780 to 0.828, with a standard deviation of 0.0104.

I then used five-fold stratified cross-validation to obtain more reliable estimates.

| Model | Cross-validated AUC |
|---|---:|
| Logistic Regression | 0.846 +/- 0.013 |
| Random Forest | 0.844 +/- 0.011 |
| XGBoost | 0.8502 +/- 0.0117 |

I compared validation curves, grid search, and random search. Grid search achieved a best AUC of 0.8468 in 72 seconds, while random search achieved 0.8464 in 76 seconds.

The final model was selected using cross-validation. Tuned XGBoost was selected because it had the highest CV AUC. Its test AUC, evaluated once at the end, was 0.8483.

K-means produced four customer segments. The riskiest segment was the New, high-cost customer group, which had a churn rate of 43%. This segment should receive early loyalty offers and onboarding support.

PCA showed that 15 of the 30 components explain 90% of the variance. This indicates that some encoded features contain overlapping information.

The main lesson from Week 3 was that a single split can be misleading, so model comparisons should use cross-validation and the test set should remain untouched until the final evaluation.

I also tested a business-based probability threshold. Since missing a churner costs PKR 6,000 and contacting a non-churner costs PKR 1,000, the calculated threshold was 0.1429. At this threshold, churn recall increased to 0.920 and the estimated cost decreased from PKR 1,082,000 to PKR 619,000 on the test data.

The main lesson from Week 2 was that accuracy alone is not enough for churn prediction. Recall, precision, ROC-AUC, and business cost are also important when deciding which customers should receive retention offers.
## Week 3: Model Optimization and Unsupervised Learning

In Week 3, I studied how much model performance can change because of random train-validation splits. Using 20 different random seeds, Logistic Regression accuracy ranged from 0.780 to 0.828, with a standard deviation of 0.0104.

I then used five-fold stratified cross-validation to obtain more reliable estimates.

| Model | Cross-validated AUC |
|---|---:|
| Logistic Regression | 0.846 +/- 0.013 |
| Random Forest | 0.844 +/- 0.011 |
| XGBoost | 0.8502 +/- 0.0117 |

I compared validation curves, grid search, and random search. Grid search achieved a best AUC of 0.8468 in 72 seconds, while random search achieved 0.8464 in 76 seconds.

The final model was selected using cross-validation. Tuned XGBoost was selected because it had the highest CV AUC. Its test AUC, evaluated once at the end, was 0.8483.

K-means produced four customer segments. The riskiest segment was the New, high-cost customer group, which had a churn rate of 43%. This segment should receive early loyalty offers and onboarding support.

PCA showed that 15 of the 30 components explain 90% of the variance. This indicates that some encoded features contain overlapping information.

The main lesson from Week 3 was that a single split can be misleading, so model comparisons should use cross-validation and the test set should remain untouched until the final evaluation.
## Week 4: From Notebook to Product

I packaged the Week 3 XGBoost churn model into a Streamlit web application called Churn Risk Advisor.

The application allows a user to:

- Enter one customer's information
- View the predicted churn probability
- View a LOW, WATCH, or HIGH risk band
- Change the contact threshold
- Test what-if changes such as contract type
- Upload a CSV file for batch scoring
- Download the scored customer file

### Model Card

**Intended use:** Rank existing telecom customers by churn risk so a retention team can prioritize follow-up calls.

**Not for:** Credit decisions, pricing decisions, or denying services.

**Dataset:** IBM Telco Customer Churn, 7,043 customers, approximately 26.5% churn.

**Model:** Tuned XGBoost, selected using five-fold cross-validation.

**Performance:** CV AUC 0.8502 +/- 0.0117; test AUC 0.8483. The test set was used once.

**Threshold:** 0.1429, based on the Week 2 cost analysis using a false-negative cost of PKR 6,000 and a false-positive cost of PKR 1,000.

**Limitations:** The model was trained on one US telecom dataset from one period. It has not been validated on Pakistani telecom data. Its relationships are associations from the dataset and should not be interpreted as proof of cause.

**Owner:** Muhammad Haissam  
**Version:** 1.0  
**Date:** October 2026  


# Week 5 — Neural Networks and Image Classification

**Student:** Muhammad Haissam  
**Course:** Applied AI  
**University:** Quaid-i-Azam University, Islamabad  
**Department:** Electronics  
**Semester:** 2

## Overview

For this lab, I trained a model to classify landscape images into six categories. I used a pretrained ResNet18 model, first training its new classification layer and then fine-tuning its final block.

## Dataset

The project uses the [Intel Image Classification dataset on Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).

The dataset contains six classes:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

| Class | Training images | Test images |
|---|---:|---:|
| Buildings | 2,191 | 437 |
| Forest | 2,271 | 474 |
| Glacier | 2,404 | 553 |
| Mountain | 2,512 | 525 |
| Sea | 2,274 | 510 |
| Street | 2,382 | 501 |
| **Total** | **14,034** | **3,000** |

I split the training images into 11,929 training images and 2,105 validation images. The separate test set contains 3,000 images.

## Approach

I used ResNet18 with pretrained ImageNet weights. Images were resized to 224 × 224 pixels and normalized. During training, I also used random crops, horizontal flips, and small brightness and contrast changes.

I trained the model in two stages:

1. **Feature extraction:** I froze the pretrained layers and trained the new classification layer for three epochs. The best validation accuracy was **90.6%**.
2. **Fine-tuning:** I unfroze ResNet18’s final block and trained it with the classification layer. The notebook contains two sequential three-epoch fine-tuning runs. The best validation accuracy from the later run was **93.9%**.

## Test results

The final model achieved **90.1% test accuracy** on the 3,000 test images.

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Buildings | 90.6% | 90.4% | 90.5% |
| Forest | 98.1% | 99.2% | 98.6% |
| Glacier | 88.5% | 77.6% | 82.7% |
| Mountain | 80.8% | 86.7% | 83.6% |
| Sea | 92.1% | 96.7% | 94.4% |
| Street | 91.6% | 91.8% | 91.7% |

Glacier was the hardest class for the model. The most frequent confusion was a glacier image classified as a mountain image, which happened 94 times. Some glacier and mountain scenes share similar visual features, which may have contributed to these errors.

## Files

- `week5-neural-networks.ipynb` — the notebook containing the data inspection, model training, learning curves, test evaluation, and error analysis.

## How to run

Open the notebook in Kaggle, attach the Intel Image Classification dataset, and select a GPU accelerator. Run the notebook cells in order.

## Reflection

Fine-tuning improved the model’s validation accuracy compared with training only the classification layer. The test results were strong overall, but the lower glacier recall shows that the model still has difficulty distinguishing some glacier scenes from mountains.
## Week 6 — Pneumonia Classification from Chest X-rays

### Overview

I trained a ResNet18 model to classify chest X-ray images as NORMAL or PNEUMONIA. I trained the new classification head first, then fine-tuned the model’s final block.

### Dataset and split

- **Dataset:** [Chest X-Ray Images (Pneumonia) — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Classes:** NORMAL and PNEUMONIA
- **Images indexed in this notebook:** 5,840
- **Training folder:** 5,216 images, split into 4,354 training and 862 validation images by patient group
- **Test set:** 624 images
- **Imbalance:** PNEUMONIA was about 2.9 times more common than NORMAL in the training folder
- **Duplicate audit:** 62 exact-duplicate file entries were flagged; 0 of 624 test images had a near-duplicate in the training set
- **Group split:** 0 patient groups were shared between the training and validation sets

The Kaggle listing reports a CC BY 4.0 license and describes the images as pediatric X-rays. The notebook’s image count is the number found in its train and test folders.

### Method

- Used ImageNet-pretrained ResNet18 with a new two-class output layer.
- Converted images to grayscale with three channels and resized them to 224 × 224.
- Used random resized crops, small rotations, and brightness/contrast changes during training.
- Applied class-weighted loss to account for the class imbalance.
- Selected the best model using validation macro-F1.

### Results

The best validation macro-F1 was **0.881** after training the classifier head and **0.945** after fine-tuning the final block.

On the test set, the model achieved **0.925 accuracy** and **0.917 macro-F1**.

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| NORMAL | 0.970 | 0.825 | 0.891 |
| PNEUMONIA | 0.904 | 0.985 | 0.942 |

A threshold of **0.362** was selected using the validation set to target recall of at least 0.95. On the test set, sensitivity was **0.990**, specificity was **0.808**, and AUC was **0.979**. At the test-set prevalence of 62.5%, PPV was **0.896**; at a 5% prevalence, estimated PPV was **0.213**.

### Grad-CAM and limitations

Most heatmaps highlighted areas around the chest, but some showed strong activation near image edges. I marked this as a possible shortcut risk, not proof of one. A follow-up check would mask image borders and markers, retrain, and compare results.

This dataset is pediatric and does not represent every patient, hospital, or X-ray system. This project is for learning only; the model is not a medical diagnostic tool and should not be used to make treatment decisions.

### Files

- `week6-pneumonia-classification.ipynb` — data audit, training, evaluation, threshold analysis, and Grad-CAM.
- `week6_model.pt` — saved model checkpoint in the Kaggle notebook output.
## Week 7: Text and Multimodal AI

This notebook covers TF-IDF, SMS spam classification, named entity recognition, regular expressions, OCR error correction, and a combined image-and-text case record.

- The hand-calculated TF-IDF example produced a cosine similarity of 0.544 between Documents 2 and 3.
- The word n-gram SMS model achieved 98.64% accuracy and 0.9688 macro-F1. The character n-gram model achieved 99.22% accuracy and 0.9819 macro-F1 on the test split.
- On the provided NER examples, F1 increased from 0.533 to 0.875 after adding entity rules. On five synthetic held-out examples, F1 increased from 0.821 to 0.900.
- All eight regex validation cases passed.
- The synthetic invoice OCR test had a character error rate of 0.000 before and after correction.
- The multimodal case-record example combined a chest X-ray model score with masked fictional note text and flagged the case for human review. This is an educational demonstration, not a medical diagnosis.
## Week 6: Pneumonia detection on paediatric chest X-rays with ResNet-18
**Who benefits:** doctors and radiographers in under-staffed clinics who must triage children's chest X-rays quickly. **Why it matters:** a missed pneumonia in a child can become life-threatening; a false alarm only costs a second look.
**Dataset:** Chest X-Ray Images (Pneumonia), Paul Mooney, Kaggle (CC BY 4.0; from Kermany et al., Guangzhou Women and Children's Medical Center); 5,856 images, 2 classes; labels by expert physicians.
**Data audit:** imbalance ratio 2.9 (3,875 vs 1,341); exact duplicates 62 files (same-patient pairs within a split); test images with a near-duplicate in train 0; split by patient ID, 0 shared groups.
**Imbalance handling:** weighted cross-entropy, weights NORMAL 1.935, PNEUMONIA 0.674.
**Results (test, used once):** macro-F1 0.919; NORMAL recall 0.829, PNEUMONIA recall 0.985; sensitivity 0.992 and specificity 0.808 at threshold 0.374 (set on val); AUC 0.979.
**Grad-CAM:** correct predictions focus on the lung fields; errors focus on image borders and objects outside the chest. Shortcut risk: framing and positioning; test by cropping to the lungs.
**Limitations:** one hospital in China, children aged 1–5 only, one type of X-ray machine; no adult, Pakistani or portable X-rays tested; PPV falls to about 21% at 5% prevalence. **Not for** diagnosis without a doctor, adults, or other diseases.

### Responsibility
1. **Who could be harmed, and how?** Healthy children flagged as positive (unnecessary antibiotics, parental stress); the few sick children the model misses (delayed treatment); and patients from hospitals unlike the training one, where accuracy is unknown.
2. **Where was the model not validated?** Adults, other hospitals and countries, portable or bedside X-rays, other lung diseases (TB, COVID), and the real 5% prevalence of a screening clinic.
3. **What is the human role?** The model only prioritises the worklist. A qualified doctor reads every image and makes the diagnosis; a negative result does not replace clinical judgement.
4. **What evidence would change my conclusions?** Testing on X-rays from a different hospital (ideally in Pakistan), the cropped-lung experiment showing whether the shortcut is real, and a prospective trial comparing doctors with and without the tool.

## Week 8: Ship It, Show It (Pneumonia Triage API)

### Overview

I turned my Week 6 chest X-ray model into a tested web service with **FastAPI**. The API serves the ResNet-18 checkpoint (`week6_model.pt`) and adds text evidence from a short clinical note, in the style of Week 7. Everything is in the [`week8-api/`](week8-api/) folder.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | none | status, model loaded, classes |
| `POST /predict` | JPEG/PNG chest X-ray | label, class probabilities, latency |
| `POST /analyze` | X-ray + clinical note (max 2,000 characters) | prediction, note with phone/CNIC masked, extracted fields, urgent words, **REFER** or **ROUTINE** with reasons |

### Design choices

- The model is loaded **once** at startup (`lifespan`), not on every request.
- Inference runs in `run_in_threadpool`, so a slow prediction does not block other requests.
- `THRESHOLD = 0.374`, the value chosen on validation in Week 6 for pneumonia recall ≥ 0.95. `POSITIVE = PNEUMONIA`.
- Urgent words for a sick child: fever, breath, cough, chest pain, wheeze, grunting, oxygen, blue lips, not feeding, drowsy.
- Phone numbers and CNICs are masked **before** anything else reads the note, so they never appear in the response.
- Bad input returns a clear 4xx error, never a crash or a stack trace.

### Example

```
POST /analyze   file = sample.jpeg   note = "Cough and fever since Monday, fast breath at night. Call 0300-1234567"

{"prediction": {"label": "PNEUMONIA", "probabilities": {"NORMAL": 0.0067, "PNEUMONIA": 0.9933}},
 "note_masked": "Cough and fever since Monday, fast breath at night. Call [PHONE]",
 "urgent_terms": ["fever", "breath", "cough"],
 "decision": "REFER",
 "reasons": ["image: P(PNEUMONIA) = 0.99", "note mentions: fever, breath, cough"],
 "disclaimer": "Decision support only; a qualified human decides."}
```

| Bad input | Status |
|---|---|
| Text file, or an X-ray declared as PDF | 415 Upload a JPEG or PNG image |
| Corrupt JPEG | 400 File is not a readable image |
| File larger than 5 MB | 413 Image larger than 5 MB |
| No file, or a note over 2,000 characters | 422 |

### Tests

`test_api.py` has 8 automated tests: health, response schema, **parity with the model called directly**, wrong type (415), too large (413), corrupt image (400), missing file (422), and **no phone or CNIC digits anywhere in the response**.

```
pytest -q test_api.py
........                                                                 [100%]
8 passed in 4.78s
```

### Latency and capacity

50 requests to `/predict` against a running uvicorn server, 1 worker, CPU only:

| Hardware | p50 | p95 | max | Throughput |
|---|---:|---:|---:|---:|
| Kaggle: Intel Xeon @ 2.00 GHz, 4 logical cores, 33.7 GB RAM | 46 ms | 59 ms | 82 ms | ~21 req/s |
| My laptop: Intel i7-6600U, 2 cores, 7.7 GB RAM | 133 ms | 152 ms | 333 ms | ~7 req/s |

By Little's law, one worker at p50 = 46 ms handles about 1 / 0.046 ≈ 21.8 requests per second, or about **1.9 million requests per day** in theory. Real traffic comes in peaks, so I would plan for a fraction of that per worker. The small gap between p50 and p95 shows latency is stable; the maximum is the first (cold) request.

### How to run

```
cd week8-api
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app:app
```

Open http://127.0.0.1:8000/docs and use "Try it out". Run the tests with `.venv\Scripts\python.exe -m pytest -q test_api.py` and the benchmark with `.venv\Scripts\python.exe bench.py` while the server is running.

### Reflection

Serving the model showed problems a notebook never does: wrong file types, huge uploads, private data in free text, and a slow model call blocking every other request. The parity test was the most useful one, because it proves the API gives exactly the same probabilities as the notebook. This is a learning project and decision support only; a qualified doctor must make every diagnosis.

### Files

- `week8-api/app.py`: the FastAPI service.
- `week8-api/test_api.py`: the 8 tests.
- `week8-api/bench.py`: the latency benchmark.
- `week8-api/week8-api.ipynb`: the Kaggle notebook that runs the API, tests and benchmark.
- `week8-api/week8-model-export.ipynb`: re-trains and exports `week6_model.pt` and `sample.jpeg`.
- `week8-api/week6_model.pt`, `sample.jpeg`, `gradcam.png`: model checkpoint, test image, Grad-CAM figure.
