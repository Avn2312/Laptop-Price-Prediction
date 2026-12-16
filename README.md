# 💻 Laptop Price Prediction

An exploratory data analysis (EDA) and machine learning project to analyze and predict laptop prices based on hardware specifications, brand, processor, display, and memory configurations.

---

## Reproduce the analysis

From the repository root on macOS or Linux with Python 3.14 (tested on 3.14.2), run

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=180 --inplace Laptop_price_prediction.ipynb
```

The last command starts a fresh Python kernel and replaces the notebook outputs. Keep `data.csv` beside the notebook. To explore the results interactively, run `python -m jupyter notebook Laptop_price_prediction.ipynb` in the same environment.

## Evaluation design

The CSV contains 893 listings. The original project documentation identifies `price` as INR. The CSV has no separate currency field. The notebook checks for finite, positive prices, missing values and duplicate listings. It drops both exported indices, converts RAM and storage to GB (1 TB = 1,024 GB) and standardizes whitespace and RAM labels.

A grouped split reserves 20% of model groups for testing (seed 42). The group key combines brand and model name after normalizing Unicode, case, spaces and punctuation. Names only define groups. An explicit feature list excludes price, any price-derived fields and `spec_rating`, whose calculation is undocumented.

Five-fold grouped cross-validation on the training set selects the lowest mean absolute error (MAE). Each Ridge and random forest pipeline fits its own numeric median imputer and scaler, categorical mode imputer and one-hot encoder within each fold. Unknown categories are ignored. The baseline predicts the training median.

## Measured results

There were no missing values or exact duplicate listings after removing the indices. Of 815 normalized model groups, 71 appeared more than once. Training used 714 listings across 652 groups. The test set contained 179 listings across 163 disjoint groups.

| Model | Training CV MAE (₹) | Test MAE (₹) | Test RMSE (₹) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Median baseline | 35,045.06 | 43,028.46 | 78,210.65 | −0.0941 |
| Ridge | 15,017.96 | 16,653.83 | 32,931.23 | 0.8060 |
| Random forest (selected) | 15,013.20 | 17,946.17 | 37,522.21 | 0.7482 |

Random forest won cross-validation by just ₹4.76 in mean MAE, much less than the fold-to-fold variation. Ridge had lower test errors and higher test R². The test results did not change the selection.

The forest's largest errors were underestimates. For the 42 listings priced at ₹100,000 or more, MAE was ₹45,954.56 and predictions averaged ₹31,760.39 below list price. MAE was ₹8,122.90 below ₹50,000 and ₹10,323.36 from ₹50,000 to under ₹100,000. The largest miss was an HP Spectre foldable listed at ₹415,000 and predicted at ₹126,592.20. The inputs do not explicitly capture a foldable design.

## Limitations

Model names are a proxy for identity. Aliases can split one product across groups, and a shared name can combine different configurations. One holdout gives limited evidence about rare premium devices. The dataset records listing prices without dates, so this evaluation cannot establish resale values or performance on future releases.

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

## 👤 Author

- **Avneesh** ([@Avn2312](https://github.com/Avn2312))
