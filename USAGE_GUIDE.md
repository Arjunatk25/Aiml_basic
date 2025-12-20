# Customer Purchase Prediction - Usage Guide

## 🚀 Application is Running!

Your Streamlit application is now live at:
- **Local URL**: http://localhost:8502
- **Network URL**: http://10.227.54.152:8502

## ✅ What Has Been Completed

### 1. Data Processing & Feature Engineering
- ✅ Loaded and cleaned 541,909 e-commerce transactions
- ✅ Created customer-level features from transaction data
- ✅ Engineered 12 predictive features including:
  - Purchase history metrics
  - Spending behavior patterns
  - Customer engagement indicators
  - Geographic information

### 2. Machine Learning Models Trained
All three models have been successfully trained and saved:

| Model | Accuracy | F1 Score | AUC Score | Status |
|-------|----------|----------|-----------|--------|
| **Random Forest** | 99.54% | 99.54% | 99.99% | ⭐ Best Model |
| Neural Network | 99.08% | 99.08% | 99.97% | ✅ Trained |
| Logistic Regression | 94.70% | 94.70% | 98.94% | ✅ Trained |

### 3. Streamlit Web Application Features

#### 🎯 Prediction Page
- **Manual Input**: Enter customer features manually
- **Sample Data**: Load pre-configured customer profiles (High/Medium/Low value)
- **Real-time Predictions**: Get instant predictions from all three models
- **Confidence Scores**: See prediction confidence for each model
- **Best Model Highlight**: Automatically highlights the best performing model

#### 📊 Model Performance Dashboard
- **Metrics Comparison**: View accuracy, precision, recall, F1, and AUC scores
- **Visual Charts**: Interactive bar charts showing model performance
- **Confusion Matrix**: Detailed confusion matrix for each model
- **Classification Reports**: Complete classification reports

#### ℹ️ About Page
- Project overview and technical details
- Dataset information
- Model descriptions
- Technical stack information

## 🎨 UI Improvements (Latest Updates)

### Fixed Issues:
1. ✅ **Radar Chart Error Fixed**: Replaced unsupported radar chart with bar chart visualization
2. ✅ **Light Theme Applied**: Full light theme with proper contrast
3. ✅ **Font Styling Updated**: Changed from Bebas Neue to Segoe UI for better readability
4. ✅ **Text Visibility**: All text now clearly visible with dark text on light backgrounds
5. ✅ **Card Styling**: Improved prediction cards with better colors and shadows
6. ✅ **Button Design**: Modern gradient buttons with hover effects

### Design Features:
- Clean white background throughout
- Dark text (#2c3e50) for excellent readability
- Color-coded predictions (green for purchase, red for no purchase)
- Professional card layouts with shadows
- Responsive column layouts
- Interactive charts with light theme

## 📁 Project Files

```
Aiml_basic/
├── DataSet/
│   └── data.csv                    # Original e-commerce data
├── models/                         # Trained models (auto-generated)
│   ├── random_forest_model.pkl
│   ├── logistic_regression_model.pkl
│   ├── neural_network_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── metadata.pkl
├── data_preprocessing.py           # Data cleaning & feature engineering
├── model_training.py              # Model training pipeline
├── app.py                         # Streamlit web application
├── test_models.py                 # Model testing script
├── run_app.py                     # Application launcher
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── USAGE_GUIDE.md                # This file
```

## 🔧 How to Use the Application

### 1. Making Predictions

**Option A: Load Sample Data**
1. Go to the "🎯 Prediction" page
2. Select a sample profile from the dropdown:
   - High-Value Customer
   - Medium-Value Customer
   - Low-Value Customer
3. Click "🔮 Predict Purchase Behavior"

**Option B: Manual Input**
1. Enter customer features in the three columns:
   - **Purchase History**: Orders, quantities, products
   - **Spending Behavior**: Prices, total spent, order values
   - **Engagement Metrics**: Recency, frequency, days between purchases
2. Select customer country
3. Click "🔮 Predict Purchase Behavior"

### 2. Understanding Results

**Main Prediction Box**
- Shows the best model's prediction
- Displays confidence percentage
- Color-coded: Purple gradient for "Will Purchase", Pink gradient for "No Purchase"

**All Model Predictions**
- Three cards showing predictions from each model
- Best model highlighted with ⭐ and green border
- Each card shows prediction and confidence

### 3. Viewing Model Performance

1. Navigate to "📊 Model Performance" page
2. View metrics comparison table
3. Explore interactive charts
4. Select individual models for detailed reports
5. View confusion matrices

## 🎯 Sample Customer Profiles

### High-Value Customer
- 50+ orders, $2,750+ spent
- Recent activity (10 days)
- 75+ unique products
- High purchase frequency (0.28)
- **Expected**: Will Purchase (99%+ confidence)

### Medium-Value Customer
- 15 orders, $420 spent
- Moderate recency (30 days)
- 25 unique products
- Medium frequency (0.17)
- **Expected**: Variable prediction

### Low-Value Customer
- 3 orders, $30 spent
- Low recency (120 days)
- 5 unique products
- Low frequency (0.1)
- **Expected**: No Purchase (high confidence)

## 🛠️ Troubleshooting

### If the app doesn't load:
```bash
# Stop the current process
# Restart with:
cd Aiml_basic
python -m streamlit run app.py --server.port 8502
```

### If models are missing:
```bash
# Retrain models:
cd Aiml_basic
python model_training.py
```

### If dependencies are missing:
```bash
# Install requirements:
pip install -r requirements.txt
```

## 📊 Model Performance Metrics Explained

- **Accuracy**: Percentage of correct predictions
- **Precision**: Of all predicted purchases, how many were correct
- **Recall**: Of all actual purchases, how many were predicted
- **F1 Score**: Harmonic mean of precision and recall (best overall metric)
- **AUC Score**: Area under ROC curve (model's ability to distinguish classes)

## 🎓 Business Use Cases

1. **Customer Segmentation**: Identify high-value vs low-value customers
2. **Marketing Campaigns**: Target likely purchasers with personalized offers
3. **Retention Strategy**: Predict and prevent customer churn
4. **Resource Allocation**: Focus sales efforts on high-probability customers
5. **Revenue Forecasting**: Estimate future purchase likelihood

## 📞 Next Steps

1. **Test the Application**: Try different customer profiles
2. **Explore Visualizations**: Check the performance dashboard
3. **Integrate with Systems**: Use the models in production
4. **Monitor Performance**: Track prediction accuracy over time
5. **Retrain Models**: Update with new data periodically

---

**🎉 Your Customer Purchase Prediction System is Ready to Use!**

Access it now at: http://localhost:8502