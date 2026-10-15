# 💻 Laptop Price Prediction

An exploratory data analysis (EDA) and machine learning project to analyze and predict laptop prices based on hardware specifications, brand, processor, display, and memory configurations.

---

## 📌 Project Overview

With the rapid expansion of laptop models and configurations in the market, estimating realistic market values based on hardware components is a practical machine learning task. This project explores a dataset of modern laptops, extracts and cleans categorical and numerical features, and visualizes price trends across different brands and hardware specifications.

---

## 📁 Repository Structure

```text
Laptop-Price-Prediction/
├── .gitignore                      # Ignored files (system, checkpoints, venvs)
├── Laptop_price_prediction.ipynb   # Jupyter Notebook containing analysis & EDA
├── data.csv                        # Dataset containing laptop specs & prices
└── README.md                       # Project documentation
```

---

## 📊 Dataset Features

The dataset (`data.csv`) contains specifications for numerous laptop models:

| Feature | Type | Description |
| :--- | :--- | :--- |
| `brand` | Categorical | Brand/Manufacturer (e.g., HP, Lenovo, Acer, Dell, Apple) |
| `name` | Categorical | Specific model name |
| `price` | Numerical | Target price in INR (₹) |
| `spec_rating` | Numerical | Specification rating score |
| `processor` | Categorical | Processor model (e.g., Intel Core i5, AMD Ryzen 5) |
| `CPU` | Categorical | Core count & thread configuration |
| `Ram` | Categorical / Numerical | RAM capacity (e.g., 8GB, 16GB) |
| `Ram_type` | Categorical | RAM technology (e.g., DDR4, DDR5, LPDDR5) |
| `ROM` | Categorical / Numerical | Storage capacity (e.g., 512GB, 1TB) |
| `ROM_type` | Categorical | Storage type (e.g., SSD, HDD) |
| `GPU` | Categorical | Dedicated / Integrated graphics card |
| `display_size` | Numerical | Display screen diagonal (in inches) |
| `resolution_width` | Numerical | Screen resolution width (px) |
| `resolution_height`| Numerical | Screen resolution height (px) |
| `OS` | Categorical | Operating System (e.g., Windows 11, macOS) |
| `warranty` | Numerical | Warranty duration (years) |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Avn2312/Laptop-Price-Prediction.git
cd Laptop-Price-Prediction
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn jupyter scikit-learn
```

### 4. Launch Jupyter Notebook
```bash
jupyter notebook Laptop_price_prediction.ipynb
```
or open it inside VS Code / your favorite IDE.

---

## 📈 Roadmap & Next Steps

- [x] Initial dataset loading and inspection
- [x] Feature identification (categorical vs numerical)
- [ ] Data preprocessing & feature engineering (extracting numeric RAM/ROM values)
- [ ] Exploratory Data Analysis & visual correlation plots
- [ ] Model training (Linear Regression, Random Forest, XGBoost)
- [ ] Model evaluation & hyperparameter tuning

---

## 👤 Author

- **Avneesh** ([@Avn2312](https://github.com/Avn2312))
