# BERT Sentiment Analysis on IMDb

## Overview

This project fine-tunes a pre-trained BERT model (`bert-base-uncased`) on the
IMDb movie review dataset for **binary sentiment classification** (positive vs.
negative reviews). It demonstrates transfer learning — adapting a large
pre-trained language model to a specific downstream NLP task.

## Dataset

- **Source:** `stanfordnlp/imdb` (HuggingFace Datasets Hub)
- **Full size:** 25,000 train reviews, 25,000 test reviews (balanced)
- **Labels:** 0 = Negative, 1 = Positive
- **Notebook subset:** 3,000 stratified training samples + 1,000 test samples

## Model

| Property | Value |
|----------|-------|
| Base model | `bert-base-uncased` |
| Parameters | 109.5M |
| Task | Sequence classification (2 labels) |
| Tokenizer | BERT WordPiece (vocab: 30,522) |

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Max sequence length | 128 |
| Optimizer | AdamW |

## Results

| Metric | Score |
|--------|-------|
| **Accuracy** | **0.887** |
| F1 (weighted) | 0.887 |
| Precision | 0.887 |
| Recall | 0.887 |

The model correctly classifies custom positive and negative reviews with
~97% confidence.

## Inference Example

| Input | Prediction |
|-------|-----------|
| "This movie was absolutely fantastic!" | Positive (97.6%) |
| "Absolutely terrible film." | Negative (97.1%) |
| "A masterpiece of cinema." | Positive (99.3%) |
| "Boring, predictable, and poorly acted." | Negative (96.5%) |

## Requirements

```bash
pip install -r requirements.txt
```

```
transformers>=5.0
datasets>=2.0
torch>=2.0
scikit-learn
numpy
pandas
matplotlib
seaborn
```

## How to Run

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Open the notebook: `jupyter notebook bert_sentiment_analysis.ipynb`
4. Run all cells from top to bottom

## File Structure

```
NLP_BERT_Sentiment_Analysis/
├── data/                    # (created at runtime — IMDb downloads here)
├── bert_sentiment_analysis.ipynb
├── bert-sentiment-imdb/     # (model checkpoint — gitignored)
├── results/                 # (training outputs — gitignored)
├── logs/                    # (tensorboard logs — gitignored)
├── requirements.txt
├── README.md
└── .gitignore
```

## Key Techniques

1. **Transfer Learning:** Leveraged pre-trained BERT weights as a foundation
2. **Tokenization:** WordPiece tokenizer with max-length truncation (128)
3. **Data Collation:** Dynamic padding for efficient batching
4. **Regularisation:** Dropout (built-in), weight decay (0.01)
5. **Evaluation:** Multi-metric (accuracy, F1, precision, recall, confusion matrix)
6. **Model Saving:** Trained model saved for reuse in downstream inference
