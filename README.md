# Federated Learning on MNIST: From Centralized to Robust Federated Learning

This project implements a progressive exploration of federated learning (FL) techniques on the MNIST digit classification task, demonstrating the evolution from centralized training to federated learning with robust aggregation against malicious clients.

## 📋 Overview

The project consists of three levels, each building upon the previous one:

- **Level 1**: Centralized training on MNIST
- **Level 2**: Federated learning with FedAvg across 10 clients
- **Level 3**: Robust federated learning with malicious client detection and reputation-based aggregation

## 🎯 Objectives

1. **Baseline Performance**: Establish a centralized training baseline (Level 1)
2. **Federated Learning**: Demonstrate federated averaging (FedAvg) across multiple clients (Level 2)
3. **Robustness**: Implement defense mechanisms against malicious clients in federated settings (Level 3)

## 📁 Project Structure

```
project/
├── FULLcode.ipynb                     # All 3 levels in a single notebook (recommended)
├── mnist_level2_fedavg.ipynb          # Level 2: FedAvg implementation (standalone)
├── mnist_level3_robust.ipynb          # Level 3: Robust FL with malicious detection (standalone)
├── level2_federated.py                # Level 2 Python script (alternative to notebook)
├── level3_robust_federated.py         # Level 3 Python script (alternative to notebook)
├── test_level3_detection.py           # Unit tests for the malicious detection algorithm
├── Project proposal_draft.docx        # Initial project proposal
├── project_report.docx                # Final project report
├── project_report.pdf                 # Final project report (PDF)
├── runs_mnist_privacy_federated/      # Output directory for metrics and plots
│   ├── central_metrics.json           # Level 1 centralized training results
│   └── central_training.png           # Level 1 training visualization
└── mnist/                             # MNIST dataset (auto-downloaded by torchvision)
```

## 🏗️ Architecture

### Model Architectures

#### Level 2 CNN
A standard convolutional neural network with batch normalization:
- **Feature Extractor**:
  - Conv2d(1→32) + BatchNorm + ReLU
  - Conv2d(32→64) + BatchNorm + ReLU + MaxPool(2)
  - Conv2d(64→128) + BatchNorm + ReLU + MaxPool(2)
- **Classifier**:
  - Linear(128×7×7 → 256) + ReLU + Dropout(0.3)
  - Linear(256 → 10)

#### Level 3 CNN
A more efficient architecture using GroupNorm and SiLU activations:
- **Feature Extractor**:
  - Conv2d(1→32) + GroupNorm + SiLU
  - Conv2d(32→64) + GroupNorm + SiLU + MaxPool(2)
  - Conv2d(64→128) + GroupNorm + SiLU + MaxPool(2)
- **Classifier**:
  - AdaptiveAvgPool2d(1×1) + Linear(128 → 10)

### Federated Learning Components

#### Client-Server Architecture
- **10 Clients**: Each client has a subset of the MNIST training data
- **Global Model**: Maintained at the server, aggregated from client updates
- **Communication Rounds**: Multiple rounds of local training → aggregation → distribution

#### Data Partitioning
- **IID (Independent and Identically Distributed)**: Data is shuffled and evenly split among clients
- Each client receives approximately 6,000 training samples

## 📊 Level-by-Level Breakdown

### Level 1: Centralized Training

**Objective**: Establish a baseline by training a model on the entire MNIST dataset in a centralized manner.

**Key Features**:
- Single model training on all 60,000 training samples
- Standard supervised learning with Adam optimizer
- Evaluation on 10,000 test samples

**Expected Performance**:
- Test accuracy: **96.02%** after 10 epochs (confirmed result)
- Baseline for comparing federated approaches

**File**: `FULLcode.ipynb` (Level 1 section)

---

### Level 2: Federated Learning (FedAvg)

**Objective**: Distribute training across 10 clients using federated averaging (FedAvg).

**Key Features**:
- **Data Distribution**: MNIST training data split into 10 IID partitions
- **Local Training**: Each client trains locally for 1 epoch per round
- **FedAvg Aggregation**: Server averages client model parameters weighted by data size
- **Communication Rounds**: 10 rounds of federated training

**Algorithm**:
1. Server initializes global model
2. For each round:
   - Server distributes global model to all clients
   - Each client trains locally on their data
   - Clients send updated parameters to server
   - Server aggregates updates: `w_global = Σ(n_i * w_i) / Σ(n_i)`
   - Server evaluates global model on test set

**Expected Performance**:
- Test accuracy: ~95-97% after 10 rounds
- Slightly lower than centralized due to data distribution and limited local epochs

**Files**:
- `mnist_level2_fedavg.ipynb` (recommended)
- `level2_federated.py` (alternative)

**Key Functions**:
- `create_clients_iid()`: Partitions dataset into IID client subsets
- `client_update()`: Performs local training on a client
- `server_aggregate()`: Aggregates client updates using weighted averaging

---

### Level 3: Robust Federated Learning

**Objective**: Defend against malicious clients in federated learning using detection and robust aggregation.

**Key Features**:
- **Malicious Client Simulation**: Client 7 sends random noise updates starting from round 3
- **Pairwise Similarity Detection**: Identifies malicious clients by analyzing cosine similarity between all client pairs
- **Reputation-Based Aggregation**: Weight client updates by reputation scores
- **Complete Exclusion**: Suspected malicious clients are excluded from aggregation

**Detection Algorithm**:
1. **Pairwise Similarity Analysis**:
   - Compute cosine similarity between all pairs of client updates
   - Calculate average similarity for each client to all others
   - Identify outliers with very low average similarity

2. **Threshold Logic**:
   - Flag clients with average similarity < 0.3
   - Require gap > 0.3 between min and max similarities
   - Prevent flagging too many clients (>33% of total)

3. **Reputation Update**:
   - Update reputation based on similarity to benign mean
   - Heavy penalty (×0.3) for suspected clients
   - Exponential moving average (α=0.9) for reputation scores

**Malicious Attack Model**:
- **Type**: Random noise injection
- **Client**: Client 7 (indexed from 0)
- **Start**: Round 3 onwards
- **Method**: Replace client update with random noise: `delta = randn_like(delta)`

**Expected Performance**:
- Test accuracy: ~94-96% after 10 rounds
- Robust against malicious client (accuracy maintained despite attack)
- Only client 7 flagged as suspect from round 3 onwards

**Files**:
- `mnist_level3_robust.ipynb` (recommended)
- `level3_robust_federated.py` (alternative)

**Key Functions**:
- `detect_malicious()`: Identifies malicious clients using pairwise similarity analysis
- `reputation_weighted_aggregate()`: Aggregates updates weighted by reputation scores
- `cosine_similarity()`: Computes cosine similarity between two parameter vectors

**Detection Example**:
```
Round 3: 
  - Normal clients (0-6, 8-9): Average similarity ~0.84 (high)
  - Malicious client (7): Average similarity ~-0.01 (near zero)
  - Gap: 0.86 → Client 7 flagged as suspect
  - Suspects: [7]
```

---

## 🚀 How to Run

### Prerequisites

```bash
pip install torch torchvision matplotlib numpy scikit-learn tqdm jupyter
```

### Running the Notebooks

1. **Level 2 (FedAvg)**:
   ```bash
   # Open Jupyter
   jupyter notebook
   # Then open and run: mnist_level2_fedavg.ipynb
   ```

2. **Level 3 (Robust FL)**:
   ```bash
   # Open Jupyter
   jupyter notebook
   # Then open and run: mnist_level3_robust.ipynb
   ```

### Running Python Scripts

```bash
# Level 2
python level2_federated.py

# Level 3
python level3_robust_federated.py
```

### Configuration

Key hyperparameters (can be adjusted in notebooks):

```python
NUM_CLIENTS = 10          # Number of clients
ROUNDS = 10              # Communication rounds
LOCAL_EPOCHS = 1         # Local training epochs per round
BATCH_SIZE = 128        # Batch size for local training
LR_LOCAL = 1e-3         # Learning rate for local training

# Level 3 specific
MALICIOUS_CLIENT = 7     # Client ID to simulate as malicious
MALICIOUS_START_ROUND = 3  # Round when malicious behavior starts
SIM_THRESHOLD = 0.3      # Similarity threshold for detection
REP_ALPHA = 0.9         # Reputation update EMA factor
```

## 📈 Results and Metrics

### Output Files

All metrics are saved in `runs_mnist_privacy_federated/`:

- `level2_fedavg_metrics.json`: FedAvg test accuracy and loss per round
- `level3_robust_metrics.json`: Robust FL metrics including suspect detection history

### Typical Results

**Level 2 (FedAvg)**:
- Round 1: ~0.47 accuracy
- Round 10: ~0.95-0.97 accuracy
- Smooth convergence to high accuracy

**Level 3 (Robust FL)**:
- Rounds 1-2: Normal training (~0.48-0.65 accuracy)
- Round 3+: Malicious client detected, accuracy stabilizes (~0.94-0.96)
- Suspects: `[7]` from round 3 onwards
- Model remains robust despite malicious updates

## 🔬 Technical Details

### Federated Learning Protocol

**FedAvg Algorithm** (Level 2):
```
Initialize: w_global = random weights
For round r = 1 to R:
    For each client i in selected_clients:
        w_i = LocalTrain(w_global, D_i)
    w_global = WeightedAverage({w_i}, {n_i})
    Evaluate(w_global, D_test)
```

**Robust Aggregation** (Level 3):
```
For round r = 1 to R:
    For each client i:
        w_i = LocalTrain(w_global, D_i)
        if i == malicious and r >= start_round:
            w_i = RandomNoise()
    suspects = DetectMalicious({w_i})
    reputations = UpdateReputations({w_i}, suspects)
    w_global = ReputationWeightedAggregate({w_i}, reputations, exclude=suspects)
```

### Detection Mechanism

The detection algorithm uses **pairwise cosine similarity** analysis:

1. For each pair of clients (i, j), compute cosine similarity: `sim(w_i, w_j)`
2. For each client i, compute average similarity: `avg_sim_i = mean(sim(w_i, w_j) for all j)`
3. Identify outliers: clients with `avg_sim_i < threshold` and large gap between min/max
4. Flag extreme outliers as malicious

**Why this works**:
- Normal clients training on similar data have high similarity (~0.8-0.9)
- Malicious client with random noise has near-zero similarity (~0.0)
- Clear separation enables reliable detection

## 🛡️ Security and Robustness

### Threat Model

- **Malicious Client**: A single client (out of 10) sends adversarial updates
- **Attack Type**: Random noise injection (simple but effective)
- **Goal**: Corrupt the global model or degrade performance

### Defense Mechanisms

1. **Detection**: Pairwise similarity analysis identifies outliers
2. **Exclusion**: Suspected clients completely excluded from aggregation
3. **Reputation**: Long-term tracking of client trustworthiness
4. **Robust Aggregation**: Weighted averaging based on reputation scores

### Limitations

- **Single Malicious Client**: Algorithm designed for minority of malicious clients
- **IID Assumption**: Current implementation assumes IID data distribution
- **Attack Type**: Random noise is simple; more sophisticated attacks may require stronger defenses

## 📚 References

- McMahan, B., et al. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data"
- Blanchard, P., et al. (2017). "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent"
- Li, T., et al. (2020). "Federated Optimization in Heterogeneous Networks"

## 👥 Authors

Ashish Reddy Mandadi — Data Security Project, Fall 2025

## 📝 License

This project is for educational purposes.

---

## 🔍 Key Takeaways

1. **Federated Learning** enables training on distributed data without centralizing it
2. **FedAvg** provides good performance while preserving data privacy
3. **Robust Aggregation** is essential to defend against malicious participants
4. **Pairwise Similarity Analysis** effectively detects outliers in federated settings
5. **Reputation Systems** provide long-term defense against persistent attackers

The project demonstrates the evolution from centralized ML to robust federated learning, highlighting both the benefits and security challenges of distributed machine learning.

