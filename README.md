# Customer Purchase Analysis - E-Commerce ML Project

## 🎯 Project Overview
This project analyzes customer purchase behavior in online retail using machine learning classification models. It predicts whether a customer will make a purchase based on their historical behavior and engagement patterns.

## 📊 Dataset
- **Source**: E-Commerce Transaction Data (541,909 records)
- **Features**: Invoice details, customer information, purchase history
- **Target**: Binary classification (Will Purchase / No Purchase)

## 🤖 Machine Learning Models
1. **Random Forest Classifier** - Best performing model (99.54% F1 Score)
2. **Logistic Regression** - Linear baseline model (94.70% F1 Score)
3. **Artificial Neural Network** - Deep learning approach (99.08% F1 Score)

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models (if not already trained)
```bash
python model_training.py
```

### 3. Run Streamlit Application
```bash
streamlit run app.py
```
or
```bash
python run_app.py
```

## 📁 Project Structure
```
Aiml_basic/
├── DataSet/
│   └── data.csv                 # E-commerce transaction data
├── models/                      # Trained model files (.pkl)
├── data_preprocessing.py        # Data cleaning and feature engineering
├── model_training.py           # Model training and evaluation
├── app.py                      # Streamlit web application
├── run_app.py                  # Application launcher
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

## 🎨 Features

### Web Application
- **Real-time Prediction**: Enter customer features and get instant predictions
- **Sample Data**: Pre-loaded customer profiles for quick testing
- **Model Comparison**: Compare performance across all three models
- **Performance Dashboard**: Detailed metrics and visualizations
- **Custom UI**: Bebas Neue typography with modern light theme

### Model Performance
- **Random Forest**: 99.54% accuracy, 99.99% AUC
- **Neural Network**: 99.08% accuracy, 99.97% AUC  
- **Logistic Regression**: 94.70% accuracy, 98.94% AUC

## 📈 Key Features Engineered
- Number of orders and total quantity purchased
- Average order value and spending patterns
- Customer recency and purchase frequency
- Product diversity and engagement metrics
- Geographic information (country-based encoding)

## 🎯 Business Applications
- **Customer Segmentation**: Identify high-value vs low-value customers
- **Marketing Targeting**: Focus campaigns on likely purchasers
- **Retention Strategy**: Predict and prevent customer churn
- **Revenue Optimization**: Prioritize resources on valuable customers

## 🛠️ Technical Stack
- **Python 3.x**: Core programming language
- **Scikit-learn**: Machine learning models and preprocessing
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualizations
- **Pandas & NumPy**: Data manipulation and analysis

## 📊 Model Evaluation Metrics
- **Accuracy**: Overall prediction correctness
- **Precision**: True positive rate among predicted positives
- **Recall**: True positive rate among actual positives
- **F1 Score**: Harmonic mean of precision and recall
- **AUC Score**: Area under the ROC curve

## 🎨 UI Design
- **Typography**: Bebas Neue font family for modern look
- **Theme**: Light, clean interface with gradient accents
- **Layout**: Responsive design with intuitive navigation
- **Interactivity**: Real-time predictions with confidence scores

## 📝 Usage Examples

### High-Value Customer Profile
- 50+ orders with $2,750+ total spent
- Recent activity (< 30 days)
- High product diversity (75+ unique items)
- Consistent purchase frequency

### Low-Value Customer Profile  
- Few orders (< 5) with minimal spending
- Infrequent purchases (> 90 days recency)
- Limited product exploration
- Low engagement metrics

## 🔮 Future Enhancements
- Real-time data pipeline integration
- Advanced deep learning models (LSTM, Transformers)
- A/B testing framework for model deployment
- Customer lifetime value prediction
- Recommendation system integration

## 📞 Support
For questions or issues, please refer to the code documentation or create an issue in the project repository.

---
**Built with ❤️ using Python, Streamlit, and Machine Learning**