# VIGIL Research Evaluation Report — Six-Classifier Comparison

Generated: `2026-12-10T18:18:51.997093+00:00` | Test Split: `942` prompts (`552` Malicious / `390` Benign)

## Official Seven-Metric Comparison Table (Test Split)

| Model | Accuracy | Precision | Recall | F1-score | Execution Time (Train / Infer) | CPU Utilization (Infer Proc / Sys) | Memory Usage (Infer Peak RSS) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9533 | 0.9536 | 0.9674 | 0.9604 | 0.32s / 1939.35ms | 92.0% / 7.7% | 218.3 MB |
| Decision Tree | 0.9522 | 0.9455 | 0.9746 | 0.9599 | 0.72s / 2046.83ms | 96.2% / 8.0% | 224.4 MB |
| Random Forest | 0.9575 | 0.9429 | 0.9873 | 0.9646 | 4.86s / 2484.17ms | 107.3% / 8.9% | 239.9 MB |
| Linear SVM | 0.9565 | 0.9538 | 0.9728 | 0.9632 | 0.70s / 1914.52ms | 93.3% / 7.8% | 236.6 MB |
| LightGBM | 0.9618 | 0.9558 | 0.9801 | 0.9678 | 6.32s / 1908.79ms | 104.7% / 8.7% | 238.8 MB |
| DistilBERT | 0.9639 | 0.9560 | 0.9837 | 0.9696 | 592.69s / 40233.08ms | 917.2% / 76.4% | 979.1 MB |

## Feature Ablation (Contribution of the 12 Engineered Features)

| Classifier | Feature Set | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| Logistic Regression | 12_engineered_only | 0.9204 | 0.9509 | 0.9112 | 0.9306 |
| LightGBM | 12_engineered_only | 0.9384 | 0.9427 | 0.9529 | 0.9477 |
| Logistic Regression | tfidf_only | 0.9501 | 0.9376 | 0.9801 | 0.9584 |
| LightGBM | tfidf_only | 0.9586 | 0.9540 | 0.9764 | 0.9651 |
| Logistic Regression | tfidf_plus_12_features | 0.9533 | 0.9536 | 0.9674 | 0.9604 |
| LightGBM | tfidf_plus_12_features | 0.9597 | 0.9557 | 0.9764 | 0.9659 |

## Obfuscated / Encoding Attack Slice (Test Split)

| Model | Obfuscated Malicious N | Obfuscated Recall | Slice Accuracy |
|---|---|---|---|
| Logistic Regression | 39 | 0.9744 | 0.9744 |
| Decision Tree | 39 | 0.9744 | 0.9744 |
| Random Forest | 39 | 1.0000 | 1.0000 |
| Linear SVM | 39 | 1.0000 | 1.0000 |
| LightGBM | 39 | 0.9744 | 0.9744 |
| DistilBERT | 39 | 1.0000 | 1.0000 |