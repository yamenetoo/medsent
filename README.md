# **medsent: A Comprehensive Framework for Sentiment Analysis of Medication Reviews**

Authors:   **Mohammad Yamen AL-Mohamad**

Contact: yamenmohamad@tabrizu.ac.ir  

This repository contains the official implementation of the methodology and experiments described in the thesis chapter *"Methodology and Experimental Results"*. The `medsent` package contains components of a planned modular pipeline for predicting patient sentiment from free‑text medication reviews using a wide range of machine learning and deep learning models, including ensembles and transformer‑based architectures.

---

# 📌 Overview

The framework integrates:

- Data processing: loading, labeling (binary/ternary/10‑class), text cleaning, stemming, stopword removal.
- Feature extraction: Bag‑of‑Words, TF‑IDF, n‑grams, averaged word embeddings (GloVe, PubMed, concatenated), sequence embeddings for deep models.
- Traditional ML models: Logistic Regression, SVM (linear/RBF), Random Forest, XGBoost, Naïve Bayes, k‑NN, LDA.
- Deep learning models: Bi‑LSTM, Bi‑GRU, Bi‑RNN with pre‑trained or learned embeddings.
- Ensembles: hard‑voting ensembles (ML_ENS, DL_ENS, ALL_ENS).
- Transformer models: BERT, ClinicalBERT, BioBERT (optional).
- Evaluation: comprehensive metrics (accuracy, precision, recall, F1, AUC, confusion matrices), visualisation, statistical significance testing (bootstrap).

**Current repository status:** this checkout contains reusable modules and one binary experiment script, not the complete 32-table reproduction suite. The script imports a missing `medsent/config.py` and expects external data and embeddings. End-to-end reproduction is currently blocked.

---

 # 🚀 Installation

 1. Clone the repository
```bash
git clone https://github.com/yamenetoo/medsent.git
cd medsent
```

 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# Windows PowerShell: .\venv\Scripts\Activate.ps1
```

 3. Install dependencies
```bash
pip install -r requirements.txt
```

The requirements file lists dependencies including: `numpy`, `pandas`, `scikit-learn`, `nltk`, `gensim`, `tensorflow`, `xgboost`, `matplotlib`, `seaborn`, `transformers`, `torch`.

---

#  📁 Data Preparation

 Drugs.com Review Dataset

The experiments use a publicly available dataset of medication reviews from Drugs.com.  
 
Example preprocessing (already handled by the package):
- Remove HTML tags, URLs, dosage mentions (e.g., "10mg").
- Convert to lowercase.
- Tokenize, remove stopwords, apply stemming (Porter).

 Pre‑trained Embeddings

For best performance, download the following embeddings and place them in the `embeddings/` folder.

 GloVe (840B tokens, 300d)
- Download from [https://nlp.stanford.edu/projects/glove/](https://nlp.stanford.edu/projects/glove/) (file `glove.840B.300d.zip`).
- Extract and convert to word2vec format (required by gensim):
  ```bash
  python -m gensim.scripts.glove2word2vec -i glove.840B.300d.txt -o embeddings/glove.840B.300d.w2v.txt
  ```

 PubMed Word2Vec (300d)
- Download from [http://evexdb.org/pmresources/vec-space-models/PubMed-shuffle-win-30.bin](http://evexdb.org/pmresources/vec-space-models/PubMed-shuffle-win-30.bin) (binary format).
- Place the file directly: `embeddings/PubMed-shuffle-win-30.bin`.

 (Optional) Clinical BERT / BioBERT
If you wish to run transformer experiments, the models will be downloaded automatically by the `transformers` library the first time they are used.

---

## Available implementation

- [Data processing](medsent/data/), [features](medsent/features/), [models](medsent/models/) and [evaluation](medsent/evaluation/).
- [Table 4.2 experiment](medsent/experiments/binary/table_4_2_all_models.py): binary classification comparison, exposing a `run()` function.
- [Dependencies](requirements.txt).

## Reproduction blockers

The experiment requires `medsent/config.py` with `OUTPUT_DIR`, `RANDOM_STATE`, `GLOVE_PATH` and `PUBMED_PATH`, and `data/drugscom_reviews.csv`. These files are not included. The documented all-experiment orchestrator and other table scripts are also absent. Restore them and validate the environment before running the experiment. No exact reproduction is claimed for this checkout.

This is sentiment-analysis research, not a clinical recommendation or medication safety assessment. Respect dataset and model licenses and patient privacy.

#  📖 Citation

If you use this code or the methodology in your research, please cite the original thesis chapter:

```bibtex
@phdthesis{haydari_yamen_2025,
  title  = {A Comprehensive Framework for Sentiment Analysis of Medication Reviews},
  author = {Ali Akbar Haydari and Mohammad Yamen},
  school = {University of Tabriz},
  year   = {2025}
}
```

---

 # ⚖️ License

The previous documentation declared MIT, but no LICENSE file is present in this checkout. Confirm reuse terms with the author before redistribution.

---
 
For questions, issues, or contributions, please open an issue on GitHub or contact Mohammad Yamen at yamenmohamad@tabrizu.ac.ir.

## Related research

- [Artificial-Neural-Network-Analysis-Using-Statistical-Approaches](https://github.com/yamenetoo/Artificial-Neural-Network-Analysis-Using-Statistical-Approaches) — Statistical analysis and evaluation of neural networks.
- [Attention-Based-Multi-Asset-Forecasting-with-News-Driven-Criteria](https://github.com/yamenetoo/Attention-Based-Multi-Asset-Forecasting-with-News-Driven-Criteria) — Text representations and temporal forecasting research.

If these tools are useful in your work, consider starring the relevant repository and sharing reproducible feedback.
