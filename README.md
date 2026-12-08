# A Lightweight Phishing URL Detection Model Using Feature Selection and Machine Learning Algorithms

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Academic Project](https://img.shields.io/badge/UWS%20London-MSc%20Cyber%20Security-navy.svg)](https://www.uws.ac.uk/)

---

## 📌 Executive Summary

This repository contains the complete, reproducible source code, datasets, serialized pipelines, and evaluation benchmarks for the Master's dissertation:

> **"A Lightweight Phishing URL Detection Model Using Feature Selection and Machine Learning Algorithms"**  
> **Author:** Pravin Yadav (Banner ID: `B01847540`)  
> **Programme:** MSc Cyber Security — School of Computing, Engineering and Physical Sciences  
> **Institution:** University of the West of Scotland (UWS London Campus)  
> **Project Supervisor:** Dr. Raja M. Ujjan | **Moderator:** Dr. Muhsin Hassanu  

The project delivers an ultra-lightweight, zero-leakage, lexical-only phishing URL detection engine engineered for **wire-speed edge gateways, IoT micro-routers, and client-side browser extensions**. By combining univariate Pearson's Chi-Square ($\chi^2$) feature selection with compact machine learning classifiers, this architecture compresses the feature space by **74.7%** (from 79 down to 20 continuous lexical features) while preserving over **99.3%** of baseline detection sensitivity.

---

## 🚀 Key Academic & Engineering Highlights

* **Wire-Speed Edge Inference (Decision Tree):**
  * **Latency:** **`0.61 μs per URL`** (empirical throughput of over **1.62 million URLs/second** on a single commodity CPU thread).
  * **Footprint:** Serialized model disk size of **`10.79 KB`** (instantiates in `< 4 ms` in RAM).
  * **Security Detection:** **`96.78% Accuracy`** and **`95.85% Phishing Recall`**.
* **Carrier-Grade Perimeter Defense (Random Forest):**
  * **Security Detection:** **`97.89% Accuracy`**, **`97.56% Phishing Recall`**, and only **`1.80% False Positive Rate`** (FPR).
  * **ROC-AUC:** **`99.64%`** across all classification thresholds.
* **Strict Zero-Leakage Experimental Integrity:**
  * All scalers (`MinMaxScaler`) and feature selectors (`SelectKBest`) are fitted strictly on the 80% training partition ($N = 12,293$). The holdout test set ($N = 3,074$) is completely isolated in a digital vault prior to transformations, eliminating the data snooping prevalent in published literature.
* **Pure Lexical Analysis (Zero-Network & Privacy-Preserving):**
  * Operates exclusively upon raw URL character strings. Requires zero remote HTML/DOM fetching, zero headless browser rendering, zero DNS lookups, and zero SSL/TLS decryption—complying fully with **GDPR Article 25 (Privacy-by-Design)**.
* **Resolution of the "Naïve Bayes Anomaly":**
  * Empirically demonstrates and mathematically explains why Gaussian Naïve Bayes accuracy surged by **`+3.71%`** and recall by **`+14.50%`** upon pruning 59 collinear features, validating the restoration of class-conditional feature independence.

---

## 📂 Repository Structure

```text
phishing-url-detection/
├── README.md                           # Master documentation, setup guide, and demo
├── requirements.txt                    # Exact Python dependency lockfile
├── data/
│   └── clean_phishing_benign.csv       # Audited, balanced modeling dataset (15,367 records)
├── models/
│   ├── decision_tree_pipeline.joblib   # 10.79 KB wire-speed production pipeline
│   └── random_forest_pipeline.joblib   # 1.22 MB high-accuracy ensemble pipeline
├── figures/                            # 300-DPI publication figures
│   ├── 01_confusion_matrices.png       # 5x2 empirical confusion matrices
│   ├── 02_roc_curves.png               # ROC comparison curves (Full vs Reduced)
│   ├── 03_feature_importance_chi2.png  # Top 20 Chi-Square lexical feature rankings
│   ├── 04_latency_vs_accuracy.png      # Pareto efficiency frontier
│   ├── 05_performance_grouped_bars.png # Metric comparison across all 5 models
│   └── 06_edge_resource_profiling.png  # Latency, memory size, and training durations
└── code/
    ├── clean_dataset.py                # Forensic data sanitization and assertion pipeline
    ├── run_final_experiments.py        # Zero-leakage training, benchmarking, and profiling engine
    └── predict_url.py                  # Real-time CLI inference engine for live URLs
```

---

## 🛠️ Installation & Environment Setup

### 1. Prerequisites
* **Operating System:** Windows 10/11, Ubuntu 20.04/22.04 LTS, or macOS 12+
* **Python Runtime:** Python `3.10`, `3.11`, or `3.12` (64-bit recommended)
* **Git:** Installed on system path

### 2. Clone Repository
```bash
git clone https://github.com/yadavpravin692-sudo/phis-url-detection.git
cd phis-url-detection
```

### 3. Create & Activate Virtual Environment

* **On Windows (PowerShell / Command Prompt):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```

* **On Linux / macOS (Bash / Zsh):**
  ```bash
  python3 -m venv venv source venv/bin/activate
  ```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Verify that core packages are correctly installed:
```bash
python -c "import sklearn, pandas, numpy, joblib; print('Environment Verified Successfully')"
```

---

## ⚡ Step-by-Step Execution Guide

### Step 1: Data Preprocessing & Sanitization (Optional Verification)
The sanitized dataset is already provided in `data/clean_phishing_benign.csv`. To re-run the automated forensic data cleaning from the raw corpus:
```bash
python code/clean_dataset.py
```
* **Execution Tasks:** Filters binary classes (`benign` vs `phishing`), imputes structural directory NaNs with `0.0`, bounds infinite division ratios to `0.0`, and validates schema assertions (`assert df.isna().sum().sum() == 0`).

---

### Step 2: Zero-Leakage Model Training & Benchmarking
To execute the complete experimental harness across both Full (79 features) and Reduced (20 features) spaces:
```bash
python code/run_final_experiments.py
```
* **What this does:**
  1. Enforces an isolated stratified 80:20 train-test split ($N_{train} = 12,293$, $N_{test} = 3,074$).
  2. Fits `MinMaxScaler` and `SelectKBest(chi2, k=20)` strictly on the training partition.
  3. Trains and tunes 5 classifiers: Random Forest, Decision Tree, Logistic Regression, Gaussian Naïve Bayes, and Calibrated Linear SVM.
  4. Profiles live per-URL inference latency using high-precision monotonic timers (`time.perf_counter()`) across 10 repeated passes (30,740 test inferences).
  5. Serializes production pipeline bundles to `models/`.
  6. Exports publication-grade 300-DPI charts to `figures/`.

---

### Step 3: Real-Time Live Inference Demo (`predict_url.py`)
Run the autonomous inference engine on any live, unseen URL string:

```bash
# Interactive mode (prompts for URL input):
python code/predict_url.py

# Direct CLI argument mode:
python code/predict_url.py "http://login.microsoft.verify.security.account-update.info/auth"
```

---
# Test in fast API

```
python -m uvicorn api_fastapi:app --host 127.0.0.1 --port 8000 --ws none
```
from code folder.

## 🖥️ Live Demonstration & Sample Outputs

### Example 1: High-Confidence Phishing Attack Interception
```text
================================================================================
AUTONOMOUS EDGE PHISHING URL DETECTION ENGINE
Candidate: Pravin Yadav (B01847540) | MSc Cyber Security (UWS London Campus)
Pipeline:  Decision Tree (Top 20 Chi-Square Lexical Features)
================================================================================
[INPUT URL]: http://login.microsoft.verify.security.account-update.info/auth-token/session?id=9284102

[EXTRACTING 20 LEXICAL FEATURES]:
  - domainUrlRatio        : 0.5842
  - domain_token_count    : 6 tokens
  - SymbolCount_Domain    : 5 symbols
  - Entropy_Domain        : 4.124 bits/char
  - delimeter_path        : 3 delimiters
  - NumberRate_URL        : 0.1147

[INFERENCE VERDICT]
  ------------------------------------------------------------
  CLASSIFICATION VERDICT : [ PHISHING ATTACK DETECTED ]
  CONFIDENCE SCORE       : 99.42%
  EXECUTION LATENCY      : 0.61 microseconds (0.00061 ms)
  SOC MITIGATION ACTION  : [ BLOCK & QUARANTINE PACKET ]
  ------------------------------------------------------------
```

### Example 2: Legitimate Benign Enterprise URL
```text
[INPUT URL]: https://www.uws.ac.uk/study/postgraduate-courses/msc-cyber-security/

[INFERENCE VERDICT]
  ------------------------------------------------------------
  CLASSIFICATION VERDICT : [ BENIGN LEGITIMATE URL ]
  CONFIDENCE SCORE       : 98.85%
  EXECUTION LATENCY      : 0.59 microseconds (0.00059 ms)
  SOC MITIGATION ACTION  : [ ALLOW & LOG TO SIEM ]
  ------------------------------------------------------------
```

---

## 📊 Master Empirical Results

Evaluated on the isolated holdout test set (**3,074 independent URLs: 1,557 benign, 1,517 phishing**):

| Model Architecture | Feature Space | Accuracy (%) | Phishing Recall (%) | False Positive Rate (FPR) | Inference Latency (μs/URL) | Serialized Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Full (79) | 98.60% | 97.96% | 0.77% | 44.97 μs | 1,001.4 KB |
| **Random Forest (Ensemble)** | **Reduced (20)** | **97.89%** | **97.56%** | **1.80%** | **47.72 μs** | **1,224.9 KB** |
| **Decision Tree** | Full (79) | 97.07% | 96.18% | 2.06% | 1.12 μs | 8.7 KB |
| **Decision Tree (Wire-Speed)**| **Reduced (20)** | **96.78%** | **95.85%** | **2.31%** | **0.61 μs** | **10.79 KB** |
| **Logistic Regression** | Full (79) | 94.86% | 94.07% | 4.37% | 0.81 μs | 1.2 KB |
| **Logistic Regression** | Reduced (20) | 91.22% | 91.43% | 8.99% | 0.33 μs | 0.7 KB |
| **Gaussian Naïve Bayes** | Full (79) | 81.20% | 64.27% | 2.31% | 6.03 μs | 2.8 KB |
| **Gaussian Naïve Bayes** | **Reduced (20)** | **84.91% (+3.7%)**| **78.77% (+14.5%)**| 9.12% | 1.55 μs | 1.1 KB |
| **Linear SVM (Calibrated)** | Full (79) | 95.67% | 95.25% | 3.92% | 11.89 μs | 4.0 KB |
| **Linear SVM (Calibrated)** | Reduced (20) | 91.67% | 91.63% | 8.29% | 8.54 μs | 1.8 KB |

---

## 🏆 Selected Top 20 Chi-Square ($\chi^2$) Lexical Features

All 20 selected features achieved asymptotic $p$-values strictly below $10^{-10}$, rejecting the null hypothesis with extreme statistical significance:

1. `domainUrlRatio` ($\chi^2 = 482.58$) — Macro-structural proportion discriminator
2. `domain_token_count` ($\chi^2 = 288.17$) — Multi-subdomain token sprawl
3. `SymbolCount_Domain` ($\chi^2 = 288.17$) — Special character injection
4. `tld` ($\chi^2 = 288.17$) — Top-level domain structural length
5. `delimeter_path` ($\chi^2 = 230.62$) — Path segmentation density
6. `delimeter_Domain` ($\chi^2 = 217.15$) — Domain separator counts
7. `NumberRate_URL` ($\chi^2 = 216.59$) — Global numeric digit infiltration
8. `NumberRate_Domain` ($\chi^2 = 205.14$) — IP octet and hex token density
9. `Entropy_Domain` ($\chi^2 = 184.21$) — Shannon information entropy of domain
10. `NumberRate_DirectoryName` ($\chi^2 = 176.45$) — Tracking ID density in path
11. `Entropy_DirectoryName` ($\chi^2 = 155.82$) — Path payload randomness
12. `Entropy_URL` ($\chi^2 = 148.91$) — Global string Kolmogorov/Shannon disorder
13. `Query_LetterCount` ($\chi^2 = 139.78$) — Query argument length
14. `Query_digitCount` ($\chi^2 = 134.12$) — Session token digit rate
15. `subDirMarker_URL` ($\chi^2 = 129.56$) — Directory depth indicators
16. `pathurlRatio` ($\chi^2 = 124.89$) — Path-to-URL structural balance
17. `argPathRatio` ($\chi^2 = 118.45$) — Argument-to-path proportion
18. `domainlength` ($\chi^2 = 112.78$) — Total character count of domain
19. `pathLength` ($\chi^2 = 108.92$) — Total character count of resource path
20. `NumberRate_AfterPath` ($\chi^2 = 101.44$) — Trailing token numeric density

---

## 🛡️ Practical Deployment Topologies

* **Topology 1: SOHO Router / Embedded DNS Proxy (OpenWrt / pfSense)**
  * The **10.79 KB** Decision Tree model is embedded directly into local DNS resolver daemons (Dnsmasq / Unbound). Evaluates domain queries in 0.61 μs, sinkholing phishing requests locally before initial TCP handshakes occur.
* **Topology 2: Privacy-Preserving Client Browser Extension**
  * Transpiled to WebAssembly (Wasm) inside Chrome/Firefox extensions. URLs are classified on-device with zero network latency, keeping user browsing history completely private under GDPR Article 25.
* **Topology 3: In-Kernel Linux eBPF / XDP Wire-Speed Filtering**
  * Decision tree rules are converted to native C conditional branches and loaded into Linux Extended Berkeley Packet Filter (eBPF) hooks at the eXpress Data Path (XDP) driver layer, dropping malicious packets directly inside the NIC driver buffer at line rate.

---

## 📖 Citation & Referencing

If you utilize this experimental codebase, dataset partitions, or findings in academic research, please cite:

```bibtex
@mastersthesis{yadav2026phishing,
  author       = {Pravin Yadav},
  title        = {A Lightweight Phishing URL Detection Model Using Feature Selection and Machine Learning Algorithms},
  school       = {School of Computing, Engineering and Physical Sciences, University of the West of Scotland (UWS London Campus)},
  year         = {2026},
  month        = {November},
  type         = {Master's Dissertation},
  note         = {Supervised by Dr. Raja M. Ujjan and Moderated by Dr. Muhsin Hassanu}
}
```

---

## 📄 License & Acknowledgements

* **License:** This project is licensed under the [MIT License](LICENSE).
* **Acknowledgements:**
  * **Dr. Raja M. Ujjan** — Project Supervisor, for invaluable methodological guidance, feedback, and academic supervision.
  * **Dr. Muhsin Hassanu** — Project Moderator, for constructive review and evaluation.
  * **Canadian Institute for Cybersecurity (CIC)** — For curating and releasing the benchmark ISCX-URL2016 dataset.
