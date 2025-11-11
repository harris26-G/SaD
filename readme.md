# 🎬 Why not Collaborative Filtering in Dual View? Bridging Sparse and Dense

**Why not do Collaborative Filtering in Dual View?**

> A cutting-edge dual-view recommendation system that jointly leverages sparse SLIM neighborhood models and dense embedding approaches for superior performance on both popular and long-tail items.

![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.8+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-supported-red)

---

## ✨ Key Features

| 🎯 Feature | 📝 Description |
|-----------|-------------|
| **Dual-View Learning** | Jointly leverages sparse SLIM neighbourhood models and dense embedding approaches |
| **🔌 Plug-and-Play** | Drop-in module for LightGCN, SimGCL, UltraGCN, etc. — boost long-tail recall with one line |
| **📊 Theory ↔ Practice** | Signal-to-Noise Ratio (SNR) analysis validated empirically on real datasets |

---

## 📋 Requirements

- **Python** 3.8+
- **PyTorch** (CUDA optional)
- **Dependencies**: NumPy, SciPy, pandas, scikit-learn

### Quick Setup

Install dependencies with your preferred tool (conda/pip/poetry):

```bash
pip install torch numpy scipy pandas scikit-learn
```

---

## 📦 Data & Configuration

**Data Format:**
- Place datasets under `./data/{DATASET}_m1/`
- Required files: `train.txt` and `test.txt` in standard user–items-per-line format

**Configuration:**
- Example config provided at `./config/sad_movielens1m_m1.ini`
- Customize parameters as needed for your dataset

---

## 🚀 Quick Start

### Running the Pipeline

Execute the integrated end-to-end pipeline with a single command:

```bash
python main.py \
  --dataset Movielens1M \
  --config_file ./config/sad_movielens1m_m1.ini
```

**Arguments:**
- `--dataset`: Dataset name used by the sparse side (e.g., `Movielens1M`)
- `--config_file`: Path to dense/evaluate config (e.g., `./config/sad_movielens1m_m1.ini`)

> By default, this executes the evaluation (test) stage. Other stages are available inside `main.py` and can be enabled if desired.

---

## 📂 Project Structure

| File | Purpose |
|------|---------|
| **main.py** | 🎯 Single entrypoint orchestrating the end-to-end pipeline |
| **model.py** | 🧠 Model implementations |
| **sparse.py** | 🔹 SLIM runner — builds user–item dataframe and fits SLIM |
| **dense.py** | 🔸 UltraGCN trainer — loads data, creates model, runs training |
| **evaluate.py** | 📊 Sparse–Dense (SD) fusion and evaluation component |
| **util.py** | 🛠️ Utilities shared across modules |
| **config/** | ⚙️ Example INI configuration files |
| **data/** | 📈 Place datasets under `{DATASET}_m1/` |

---

## 📖 How It Works

The SaD (Sparse and Dense) framework combines two complementary approaches:

1. **Sparse View (SLIM)**: Captures neighborhood-based item similarities, excelling at popular item recommendations
2. **Dense View (Embeddings)**: Learns latent representations, better generalizing to long-tail items
3. **Fusion**: Intelligently merges predictions from both views using Signal-to-Noise Ratio (SNR) analysis

This dual approach addresses the trade-off between coverage and accuracy in recommendation systems.

---

## 📄 License

This project is released under the **MIT License**.

---

## 📚 Citation

If you find SaD useful in your research, please star the repo and cite our work. Thank you! ⭐
