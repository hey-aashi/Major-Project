# Self-Healing Network Security Framework

This project implements an autonomous, multi-tier network security framework designed to detect, triage, and remediate network intrusions in real-time. The architecture is inspired by the roadmap provided in the **"Review of Machine Learning in Network Intrusion Detection"** paper, focusing on deep learning for robust detection and autonomous response for self-healing capabilities.

## System Architecture

The framework operates on a **3-Tier Self-Healing Architecture**:

1.  **Tier 1: Detection (Deep Learning)**
    - Uses a **Hybrid CNN-LSTM** model implemented in [detection_model.py](models/detection_model.py).
    - **CNN (Conv1D)**: Extracts spatial features from packet headers and flow statistics.
    - **LSTM**: Captures temporal dependencies and sequential patterns in network traffic.
    - **Explainability**: Integrated with **SHAP** to provide data-driven justifications for every malicious detection.

2.  **Tier 2: Triage (Severity Scoring)**
    - A lightweight **Random Forest Classifier** in [triage_engine.py](models/triage_engine.py) maps detected attack labels to a **Severity Score (0-10)** and **Priority Level (Low, Medium, High)**.
    - Based on a predefined impact dictionary for the UNSW-NB15 dataset.

3.  **Tier 3: Remediation (Autonomous Action)**
    - The [action_broker.py](remediation/action_broker.py) executes autonomous responses:
        - **IP Blocking**: Simulated IPTables firewall rules for high-severity threats.
        - **Node Isolation**: VLAN isolation for critical threats like Worms or Backdoors.
        - **Rate Limiting**: Traffic control for medium-severity anomalies.
    - Calculates **Time-to-Mitigation (TTM)** for every action taken.

---

## Setup & Execution

### 1. Environment Setup
Ensure you have Python 3.10+ installed. It is recommended to use a virtual environment:

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install pandas numpy scikit-learn tensorflow shap matplotlib
```

### 2. Running the Framework
To run the end-to-end integration simulation and generate a performance report:

```bash
python main.py
```

### 3. Adversarial Testing
To test the model's robustness against perturbed 'DoS' attacks:

```bash
python tests/adversarial_test.py
```

---

## Performance Comparison: Autonomous vs. Manual

The framework significantly reduces the response window from detection to mitigation.

| Metric | Autonomous System (This Project) | Traditional Manual Response |
| :--- | :--- | :--- |
| **Detection Speed** | Milliseconds | Minutes to Hours |
| **Triage Logic** | Algorithmic (RF Engine) | Manual SOC Analysis |
| **Time-to-Mitigation (TTM)** | **~0.15 - 0.70 seconds** | **~30 minutes** (Placeholder) |
| **Consistency** | 24/7 Policy-driven | Human-dependent |

---

## Project Structure

- `data_preprocessing/`: [loader.py](data_preprocessing/loader.py) - UNSW-NB15 dataset loading and 3D reshaping.
- `models/`:
    - [detection_model.py](models/detection_model.py) - Hybrid DL model and SHAP explainability.
    - [triage_engine.py](models/triage_engine.py) - RF-based severity and priority scoring.
- `remediation/`: [action_broker.py](remediation/action_broker.py) - Autonomous response broker.
- `tests/`: [adversarial_test.py](tests/adversarial_test.py) - Robustness testing against jitter and noise.
- `main.py`: End-to-end integration and reporting script.

---
*Developed as part of a major project exploring self-healing network security architectures.*
