# Phishing URL Detection with PyTorch

This project compares two multilayer perceptron training configurations for binary URL classification. The workflow extracts lexical and structural features from URL strings and evaluates both models on a held-out split.

## Dataset and setup

The script expects a local CSV at `data/dataset.csv` with `URL` and `Label` columns. It treats `bad` as the positive class and maps every other label to the negative class. Use data with known provenance and confirm that its labels match this convention before training. The original experiment was documented as using over 800,000 labeled URLs. The exact dataset snapshot, source and license are undocumented in this repository.

```bash
git clone https://github.com/elgiar22/phishing-url-detection.git
cd phishing-url-detection
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The script drops missing URLs and labels, removes exact duplicate URLs, and uses stratified splits of approximately 64% training, 16% validation and 20% testing. The scaler is fit on the training features.

## Reported results

The original experiment compared learning rates of 0.001 and 0.01. Binary precision, recall and F1 use the phishing label as the positive class at the script's 0.5 decision threshold. ROC-AUC uses the prediction scores across thresholds.

| Test metric | Learning rate 0.001 | Learning rate 0.01 |
| --- | ---: | ---: |
| Accuracy | 91.84% | 91.64% |
| Loss (BCE) | 0.2755 | 0.3163 |
| F1 | 0.8802 | 0.8681 |
| Precision | 0.8819 | 0.9401 |
| Recall | 0.8786 | 0.8064 |
| ROC-AUC | 0.9720 | 0.9674 |

The learning rate of 0.001 yielded higher F1, recall and ROC-AUC in this comparison. The learning rate of 0.01 yielded higher precision. The script prints test metrics and saves training curves to [results/](results/).

## Evaluation limitations

The reported results describe one random split of the original data. Related URLs from the same domain or campaign can occur across splits, and the results provide limited evidence about performance on new domains or later campaigns. Domain-grouped and time-based evaluation would test those cases. This experiment assesses URL strings alone, so it cannot account for page content or redirects.
