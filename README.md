# The Discount Trap: Predicting and Preventing Profit Loss in Retail

A Machine Learning project that predicts potential profit losses and estimates profit or loss amounts for retail orders using historical sales data.

🚀 Live Demo: [Try The Discount Trap](https://discount-trap-profit-prediction-b6v4rwbogpfukdaxm72h4p.streamlit.app/)

## Project Overview

In retail, increasing sales does not always mean increasing profits. High discounts, product categories, and other order-related factors can affect profitability.

**The Discount Trap** uses machine learning to help identify potentially unprofitable retail orders and estimate their expected profit or loss.

The project uses two machine learning approaches:

- **Classification:** Predicts whether an order is likely to result in a loss.
- **Regression:** Estimates the profit or loss amount for an order.

A Streamlit web application allows users to enter order details and view both predictions.

## Objectives

- Identify retail orders that may result in financial losses.
- Predict potential loss-making orders using classification.
- Estimate profit or loss amounts using regression.
- Provide an interactive interface for testing different order scenarios.
- Demonstrate how machine learning can support retail decision-making.

## Dataset

**Dataset:** Sample Superstore

The dataset contains retail order information, including:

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

The dataset contains approximately 9,994 order records.

The `Order Month` feature was extracted from the order date for model training.

## Technologies Used

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib |
| Web Application | Streamlit |
| Development | Google Colab / Jupyter Notebook |
| Version Control | Git & GitHub |

## Machine Learning Approach

### 1. Data Preprocessing

- Cleaned and prepared the dataset.
- Extracted the order month from the order date.
- Selected relevant features for model training.
- Applied One-Hot Encoding to categorical variables.
- Used a preprocessing pipeline to handle categorical and numerical features.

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

### 3. Classification – Loss Prediction

The classification model predicts whether an order is potentially loss-making.

**Target variable:**

- `1` – Loss (`Profit < 0`)
- `0` – No Loss (`Profit >= 0`)

**Algorithm:** Random Forest Classifier

### 4. Regression – Profit Prediction

The regression model estimates the expected profit or loss amount for an order.

**Target variable:** Profit

**Algorithm:** Random Forest Regressor

### 5. Data Leakage Prevention

The dataset was split using `StratifiedGroupKFold`, with Order ID used for grouping. This helps prevent records belonging to the same order from appearing in both training and testing sets.

## Streamlit Application

The project includes an interactive Streamlit application where users can enter retail order details and obtain predictions.

**Application features:**

- Enter discount, quantity, and sales amount.
- Select shipping mode, customer segment, and region.
- Select product category and sub-category.
- Choose the order month.
- Predict potential loss or profitability.
- View the estimated profit or loss amount.

## Project Structure

```text
discount-trap-profit-prediction/
│
├── models/
│   ├── random_forest_classification.pkl
│   └── random_forest_regression_small.pkl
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

The trained machine learning models are stored in the `models/` directory.

- `random_forest_classification.pkl` – Trained classification pipeline.
- `random_forest_regression_small.pkl` – Trained regression pipeline.

Both models include their preprocessing steps.

## Important Note

The predictions are estimates based on historical retail data and trained machine learning models. They are intended for educational and analytical purposes and should not be treated as guaranteed financial outcomes.

The project identifies potential patterns in retail profitability; it does not establish that discounts alone cause financial losses.

## Future Improvements

- Experiment with additional machine learning algorithms.
- Improve model performance through hyperparameter tuning.
- Add more interactive visualizations.
- Extend the application with historical sales analysis.
- Explore additional features that may help improve profit prediction.

## Author

**Megha**

Interested in Data Science, Machine Learning, and Data Analytics.

## Acknowledgements

- Original creators of the Sample Superstore dataset.

**Dataset:** Sample Superstore  
**Original Source:** Tableau Public Sample Data

The dataset contains 9,994 retail transaction records and 21 columns covering customer information, product details, sales, discounts, and profit.

**Source:** https://public.tableau.com/app/learn/sample-data
**Alternate download source:** https://www.kaggle.com/datasets/vivek468/superstore-dataset-final
The dataset is provided for educational and analytical purposes.
- Scikit-learn, Pandas, NumPy, Matplotlib, and Streamlit communities.

