# The Discount Trap: Predicting and Preventing Profit Loss in Retail

An end-to-end **Machine Learning and Deep Learning project** that predicts potential profit losses, estimates retail order profitability, and identifies unusual transaction patterns using historical retail sales data.

🚀 **Live Demo:** [Try The Discount Trap](https://discount-trap-profit-prediction-b6v4rwbogpfukdaxm72h4p.streamlit.app/)

## Project Overview

In retail, increasing sales does not always mean increasing profits. Discounts, product categories, order quantities, and other factors can influence profitability.

**The Discount Trap** explores retail profitability using Machine Learning and Deep Learning techniques. It combines classification, regression, and anomaly detection to provide insights into potential financial losses and unusual transaction patterns.

The project implements five models:

- **Random Forest Classifier:** Predicts whether an order is potentially loss-making.
- **Random Forest Regressor:** Estimates the expected profit or loss amount.
- **MLP Classifier:** Uses a neural network to predict potential loss-making orders.
- **MLP Regressor:** Estimates profit using a neural network.
- **Autoencoder:** Identifies unusual transaction patterns through reconstruction error.

An interactive Streamlit application brings these models together, allowing users to enter order details and explore their predictions.

## Objectives

- Identify potentially loss-making retail orders.
- Predict potential financial losses using classification models.
- Estimate profit or loss amounts using regression models.
- Compare traditional Machine Learning models with neural networks.
- Detect unusual transaction patterns using an Autoencoder.
- Build and deploy an interactive prediction application.

## Dataset

**Dataset:** Sample Superstore

The dataset contains approximately 9,994 retail order records and includes information such as:

- Order ID
- Order Date
- Ship Mode
- Segment
- Region
- Category
- Sub-Category
- Sales
- Quantity
- Discount
- Profit

The `Order Month` feature was extracted from the order date and used as an additional model input.

**Dataset sources:**
- [Tableau Public Sample Data](https://public.tableau.com/app/learn/sample-data)
- [Kaggle – Superstore Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)

## Technologies Used

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Neural Networks | MLP, Autoencoder |
| Model Storage | Joblib, Keras |
| Web Application | Streamlit |
| Development | Google Colab / Jupyter Notebook |
| Version Control | Git & GitHub |

## Project Methodology

### 1. Data Preprocessing

- Cleaned and prepared the retail dataset.
- Extracted the order month from the order date.
- Selected relevant features for model training.
- Applied One-Hot Encoding to categorical features.
- Applied StandardScaler to numerical features for Deep Learning.
- Used separate preprocessing pipelines for Machine Learning and Deep Learning models.

### 2. Feature Selection

The models use the following input features:

- Discount
- Quantity
- Sales
- Ship Mode
- Segment
- Region
- Category
- Sub-Category
- Order Month

### 3. Data Leakage Prevention

The data was split using `StratifiedGroupKFold`, with `Order ID` used for grouping.

This helps prevent records belonging to the same order from appearing in both training and testing sets.

## Machine Learning Models

### 1. Classification – Loss Prediction

**Algorithm:** Random Forest Classifier

The classification model predicts whether a retail order is potentially loss-making.

**Target variable:**

- `1` – Loss (`Profit < 0`)
- `0` – No Loss (`Profit >= 0`)

### 2. Regression – Profit Prediction

**Algorithm:** Random Forest Regressor

The regression model estimates the expected profit or loss amount for a retail order.

**Target variable:** Profit

## Deep Learning Models

### 1. MLP Classifier

A Multi-Layer Perceptron neural network was developed to predict potential loss-making orders.

**Architecture:**
- Dense layer – 128 neurons, ReLU
- Dropout – 0.30
- Dense layer – 64 neurons, ReLU
- Dropout – 0.20
- Dense layer – 32 neurons, ReLU
- Output layer – 1 neuron, Sigmoid

**Evaluation metrics:**

| Metric | Score |
|---|---:|
| Accuracy | 90.92% |
| Precision | 69.70% |
| Recall | 94.22% |
| F1-Score | 80.13% |
| ROC-AUC | 98.36% |

### 2. MLP Regressor

A neural network was developed to estimate the profit or loss amount of retail orders.

**Architecture:**
- Dense layer – 128 neurons, ReLU
- Dropout – 0.25
- Dense layer – 64 neurons, ReLU
- Dropout – 0.15
- Dense layer – 32 neurons, ReLU
- Output layer – 1 neuron, Linear

**Evaluation metrics:**

| Metric | Score |
|---|---:|
| MAE | 26.1103 |
| RMSE | 74.0701 |
| R² Score | 0.8189 |

### 3. Autoencoder – Anomaly Detection

An Autoencoder was implemented to identify unusual retail transaction patterns.

The model was trained using non-loss-making training records to learn their underlying patterns.

**Architecture:**

- Input layer
- Encoder – 64 neurons
- Encoder – 32 neurons
- Bottleneck – 16 neurons
- Decoder – 32 neurons
- Decoder – 64 neurons
- Reconstruction output layer

**Anomaly detection approach:**

1. Train the Autoencoder using non-loss-making training records.
2. Reconstruct the input transactions.
3. Calculate reconstruction error using Mean Squared Error.
4. Set the anomaly threshold using the 95th percentile of reconstruction errors on normal training records.
5. Flag transactions whose reconstruction error exceeds the threshold.

**Anomaly threshold:** `0.024596`

**Exploratory evaluation against loss labels:**

| Metric | Score |
|---|---:|
| ROC-AUC | 0.8459 |
| Average Precision | 0.7192 |

*Note: The dataset does not contain independent anomaly labels. These metrics compare anomaly flags with financial loss labels and are exploratory only. An unusual transaction pattern does not necessarily indicate a financial loss.*

## Model Performance Comparison

### Classification

| Model | Accuracy |
|---|---:|
| Logistic Regression | 94.53% |
| Random Forest Classifier | 94.24% |
| MLP Classifier | 90.92% |

### Regression

| Model | RMSE | R² Score |
|---|---:|---:|
| Random Forest Regressor | 74.6251 | 0.8162 |
| MLP Regressor | 74.0701 | 0.8189 |

The MLP Regressor achieved a slightly lower RMSE and higher R² score than the Random Forest Regressor in the reported test results.

The MLP Classifier achieved a high recall for the loss class, while the Random Forest Classifier achieved higher overall accuracy.

## Streamlit Application

The project includes an interactive Streamlit application that integrates the trained Machine Learning and Deep Learning models.

**Application features:**

- Enter discount, sales amount, and quantity.
- Select shipping mode, customer segment, and region.
- Select product category and sub-category.
- Choose the order month.
- View Random Forest and MLP loss predictions.
- View MLP loss probability.
- Compare profit estimates from both regression models.
- View Autoencoder reconstruction error.
- Identify unusual transaction patterns using the anomaly threshold.

🚀 **Live Application:** [The Discount Trap – Streamlit](https://discount-trap-profit-prediction-b6v4rwbogpfukdaxm72h4p.streamlit.app/)

## Project Structure

```text
discount-trap-profit-prediction/
│
├── models/
│   ├── random_forest_classification.pkl
│   └── random_forest_regression_small.pkl
│
├── dl_models/
│   ├── mlp_classifier.keras
│   ├── mlp_regressor.keras
│   ├── retail_autoencoder.keras
│   ├── dl_preprocessor.pkl
│   └── anomaly_threshold.pkl
│
├── notebooks/
│   └── PROJECT_DISCOUNT_TRAP.ipynb
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/meghawwk/discount-trap-profit-prediction.git
```

### 2. Navigate to the project directory

```bash
cd discount-trap-profit-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Files

The trained models are organized into two directories.

**Machine Learning – `models/`**

- `random_forest_classification.pkl` – Trained Random Forest classification pipeline.
- `random_forest_regression_small.pkl` – Trained Random Forest regression pipeline.

**Deep Learning – `dl_models/`**

- `mlp_classifier.keras` – Trained MLP classification model.
- `mlp_regressor.keras` – Trained MLP regression model.
- `retail_autoencoder.keras` – Trained Autoencoder model.
- `dl_preprocessor.pkl` – Fitted Deep Learning preprocessing pipeline.
- `anomaly_threshold.pkl` – Saved anomaly detection threshold.

## Important Notes and Limitations

- Predictions are estimates based on historical retail data and trained models.
- Predictions are not guaranteed financial outcomes.
- An anomaly flag indicates an unusual transaction pattern, not necessarily a financial loss.
- The Autoencoder was trained on non-loss-making records, but independent anomaly labels were not available for evaluation.
- The project identifies patterns in retail profitability; it does not establish that discounts alone cause financial losses.

## Future Improvements

- Explore additional features and datasets to improve model generalization.
- Perform further model validation on unseen retail data.
- Improve the interpretability of model predictions.
- Add more interactive performance and transaction visualizations.
- Explore real-world anomaly detection datasets with independent anomaly labels.

## Author

**Megha**

Interested in Data Science, Machine Learning, Deep Learning, and Data Analytics.

## Acknowledgements

- Original creators of the Sample Superstore dataset.
- Tableau Public for providing sample data.
- Scikit-learn, TensorFlow, Keras, Pandas, NumPy, Matplotlib, and Streamlit communities.

**Project:** The Discount Trap – Predicting and Preventing Profit Loss in Retail

**Dataset:** Sample Superstore

**Deployment:** Streamlit Community Cloud
