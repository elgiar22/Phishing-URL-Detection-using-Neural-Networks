# Phishing URL Detection using Neural Networks

## Problem Description
Phishing remains a prevalent cybersecurity threat where malicious actors create deceptive websites to steal sensitive user information, such as login credentials and financial data. Traditional blacklisting is often too slow to block newly generated phishing domains. This project tackles the problem by applying **Machine Learning (Neural Networks)** to analyze the lexical and structural properties of a URL (such as length, entropy, and special character counts). By doing so, it can detect malicious URLs in real-time, even if they have never been encountered before.

## Dataset Link
The model is trained and evaluated on a comprehensive dataset consisting of over 800,000 labeled URLs (legitimate vs. phishing).
* **Local Path:** `data/dataset.csv`

*(Note: Please ensure the dataset is placed in the `data/` directory before running the project).*

## Results (Comparison Table)
We ran two experiments comparing different learning rates (0.001 vs 0.01) on the Multi-Layer Perceptron (MLP) architecture. The model with `lr=0.001` (Experiment 1) achieved a better overall balance of F1 Score and ROC-AUC.

| Metric | Experiment 1 (LR = 0.001) | Experiment 2 (LR = 0.01) |
| :--- | :--- | :--- |
| **Test Accuracy** | 91.84% | 91.64% |
| **Test Loss (BCE)** | 0.2755 | 0.3163 |
| **F1 Score** | 0.8802 | 0.8681 |
| **Precision** | 0.8819 | 0.9401 |
| **Recall** | 0.8786 | 0.8064 |
| **ROC-AUC Score** | 0.9720 | 0.9674 |

## Instructions for Running the Project

### 1. Install Dependencies
Ensure you have Python installed. You can install the required dependencies using the provided `requirements.txt` file. It is recommended to use a virtual environment:
```bash
pip install -r requirements.txt
```

### 2. Run the Script
Run the main Python script to parse the dataset, extract the URL features, and train the neural network models:
```bash
python main.py
```
*Note: Feature extraction processes over 800,000 URLs and may take 10-15 minutes to complete. Please allow the script to run without interruption.*

### 3. Outputs
After training, the script will evaluate the models on the test set and generate performance evaluation charts. Check the `results/` directory for the output plots:
* `results/training_metrics_exp1.png`
* `results/training_metrics_exp2.png`

## Contact Information

### Ahmed Elgiar

- **Student ID:** 2023017870
- **Phone:** +20 109 691 0575
- **Email:** ahmedwaelgiar@gmail.com
