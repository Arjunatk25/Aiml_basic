import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Bebas Neue font and light theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&display=swap');
    
    .bebas-neue-regular {
        font-family: "Bebas Neue", sans-serif;
        font-weight: 400;
        font-style: normal;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
        font-weight: 600;
        color: #2c3e50 !important;
    }
    
    .main-title {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 1.5rem;
        font-weight: 400;
        color: #6c757d;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background-color: #ffffff;
        padding: 25px;
        border-radius: 15px;
        border: 2px solid #e9ecef;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 15px 0;
        color: #2c3e50;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .best-model {
        background-color: #f8fff9;
        border: 2px solid #28a745;
        box-shadow: 0 6px 12px rgba(40, 167, 69, 0.2);
    }
    
    .metric-card h3 {
        color: #2c3e50 !important;
        font-size: 1.4rem;
        margin-bottom: 10px;
        font-weight: 600;
    }
    
    .metric-card p {
        color: #495057 !important;
        font-size: 1.1rem;
        margin: 8px 0;
        font-weight: 500;
    }
    
    .prediction-box {
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin: 20px 0;
        font-family: "Bebas Neue", sans-serif;
    }
    
    .will-purchase {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    .no-purchase {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    
    .stButton>button {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        padding: 12px 35px;
        border: none;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #5a6fd8 0%, #6a4190 100%);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        transform: translateY(-2px);
    }
    
    /* Ensure all text is visible in light theme */
    .stApp {
        background-color: #ffffff;
        color: #2c3e50;
    }
    
    .stSelectbox label, .stNumberInput label, .stRadio label {
        color: #2c3e50 !important;
        font-weight: 600 !important;
        font-family: 'Segoe UI', sans-serif !important;
    }
    
    .stMarkdown {
        color: #2c3e50 !important;
    }
    
    .stDataFrame {
        background-color: white;
    }
    
    /* Fix text visibility issues */
    .stText, .stCode, pre {
        color: #2c3e50 !important;
        background-color: #f8f9fa !important;
    }
    
    /* Style for metric cards */
    .stMetric {
        background-color: white;
        padding: 10px;
        border-radius: 5px;
        border: 1px solid #dee2e6;
    }
    
    /* Ensure sidebar text is visible */
    .css-1d391kg {
        color: #2c3e50 !important;
    }
    
    /* Fix sidebar navigation text visibility */
    .stSidebar .stRadio > label {
        color: #2c3e50 !important;
        font-weight: 600 !important;
    }
    
    .stSidebar .stRadio > div {
        color: #2c3e50 !important;
    }
    
    .stSidebar .stRadio > div > label {
        color: #2c3e50 !important;
    }
    
    .stSidebar h1 {
        color: #2c3e50 !important;
    }
    
    /* Fix all sidebar elements */
    .stSidebar * {
        color: #2c3e50 !important;
    }
    
    /* Specific fix for radio button text */
    .stSidebar [data-testid="stRadio"] > label {
        color: #2c3e50 !important;
    }
    
    .stSidebar [data-testid="stRadio"] label {
        color: #2c3e50 !important;
    }
</style>
""", unsafe_allow_html=True)

# Load models and preprocessing objects
@st.cache_resource
def load_models():
    """Load all trained models and preprocessing objects"""
    models = {}
    
    try:
        # Load individual models
        with open('models/random_forest_model.pkl', 'rb') as f:
            models['Random Forest'] = pickle.load(f)
        
        with open('models/logistic_regression_model.pkl', 'rb') as f:
            models['Logistic Regression'] = pickle.load(f)
        
        with open('models/neural_network_model.pkl', 'rb') as f:
            models['Neural Network'] = pickle.load(f)
        
        # Load preprocessing objects
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('models/label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        with open('models/metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        return models, scaler, label_encoder, metadata
    
    except FileNotFoundError:
        st.error("Models not found! Please train the models first by running model_training.py")
        return None, None, None, None

# Load sample data
@st.cache_data
def load_sample_data():
    """Load sample customer data for quick testing"""
    samples = {
        "High-Value Customer": {
            "NumOrders": 50,
            "TotalQuantity": 500,
            "AvgQuantity": 10,
            "AvgUnitPrice": 5.5,
            "TotalSpent": 2750,
            "AvgOrderValue": 55,
            "SpendingStd": 15,
            "DaysBetweenPurchases": 180,
            "Recency": 10,
            "NumProducts": 75,
            "PurchaseFrequency": 0.28,
            "Country": "United Kingdom"
        },
        "Medium-Value Customer": {
            "NumOrders": 15,
            "TotalQuantity": 120,
            "AvgQuantity": 8,
            "AvgUnitPrice": 3.5,
            "TotalSpent": 420,
            "AvgOrderValue": 28,
            "SpendingStd": 8,
            "DaysBetweenPurchases": 90,
            "Recency": 30,
            "NumProducts": 25,
            "PurchaseFrequency": 0.17,
            "Country": "France"
        },
        "Low-Value Customer": {
            "NumOrders": 3,
            "TotalQuantity": 15,
            "AvgQuantity": 5,
            "AvgUnitPrice": 2.0,
            "TotalSpent": 30,
            "AvgOrderValue": 10,
            "SpendingStd": 2,
            "DaysBetweenPurchases": 30,
            "Recency": 120,
            "NumProducts": 5,
            "PurchaseFrequency": 0.1,
            "Country": "Germany"
        }
    }
    return samples

def make_prediction(features, models, scaler, label_encoder):
    """Make predictions using all models"""
    
    # Encode country
    country = features.pop('Country')
    try:
        country_encoded = label_encoder.transform([country])[0]
    except:
        country_encoded = 0  # Default encoding for unknown countries
    
    # Create feature array
    feature_array = np.array([
        features['NumOrders'],
        features['TotalQuantity'],
        features['AvgQuantity'],
        features['AvgUnitPrice'],
        features['TotalSpent'],
        features['AvgOrderValue'],
        features['SpendingStd'],
        features['DaysBetweenPurchases'],
        features['Recency'],
        features['NumProducts'],
        features['PurchaseFrequency'],
        country_encoded
    ]).reshape(1, -1)
    
    # Scale features
    features_scaled = scaler.transform(feature_array)
    
    # Make predictions with all models
    predictions = {}
    for name, model in models.items():
        pred = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        predictions[name] = {
            'prediction': pred,
            'probability': proba
        }
    
    return predictions

def create_performance_charts(metadata):
    """Create MAE and RMSE comparison chart like the provided image"""
    
    model_scores = metadata['model_scores']
    
    # Prepare data for MAE and RMSE chart
    models = list(model_scores.keys())
    # Scale values by 1000 for better visualization (convert to per-mille)
    mae_values = [model_scores[model]['mae'] * 1000 for model in models]
    rmse_values = [model_scores[model]['rmse'] * 1000 for model in models]
    
    # Create the chart similar to the provided image
    fig = go.Figure()
    
    # Add MAE bars
    fig.add_trace(go.Bar(
        name='MAE',
        x=models,
        y=mae_values,
        marker_color='#87CEEB',  # Light blue like in the image
        text=[f'{v:.1f}‰' for v in mae_values],
        textposition='auto',
        width=0.4,
        offset=-0.2
    ))
    
    # Add RMSE bars
    fig.add_trace(go.Bar(
        name='RMSE',
        x=models,
        y=rmse_values,
        marker_color='#FFA07A',  # Light salmon/orange like in the image
        text=[f'{v:.1f}‰' for v in rmse_values],
        textposition='auto',
        width=0.4,
        offset=0.2
    ))
    
    # Update layout to match the style in the image
    fig.update_layout(
        title={
            'text': 'Model Performance Comparison',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': '#2c3e50'}
        },
        xaxis_title='Models',
        yaxis_title='Error (‰)',
        height=400,
        width=600,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#2c3e50', size=12),
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        ),
        margin=dict(l=50, r=100, t=80, b=50)
    )
    
    # Update axes
    fig.update_xaxes(
        title_font=dict(color='#2c3e50', size=14),
        tickfont=dict(color='#2c3e50', size=12),
        showgrid=False
    )
    fig.update_yaxes(
        title_font=dict(color='#2c3e50', size=14),
        tickfont=dict(color='#2c3e50', size=12),
        showgrid=True,
        gridcolor='lightgray',
        gridwidth=0.5
    )
    
    return fig

def create_accuracy_comparison_chart(metadata):
    """Create additional accuracy comparison chart"""
    
    model_scores = metadata['model_scores']
    models = list(model_scores.keys())
    
    # Create accuracy comparison
    accuracy_values = [model_scores[model]['accuracy'] * 100 for model in models]  # Convert to percentage
    f1_values = [model_scores[model]['f1_score'] * 100 for model in models]
    
    fig = go.Figure()
    
    # Add accuracy bars
    fig.add_trace(go.Bar(
        name='Accuracy (%)',
        x=models,
        y=accuracy_values,
        marker_color='#32CD32',  # Green
        text=[f'{v:.1f}%' for v in accuracy_values],
        textposition='auto',
        width=0.4,
        offset=-0.2
    ))
    
    # Add F1 Score bars
    fig.add_trace(go.Bar(
        name='F1 Score (%)',
        x=models,
        y=f1_values,
        marker_color='#4169E1',  # Blue
        text=[f'{v:.1f}%' for v in f1_values],
        textposition='auto',
        width=0.4,
        offset=0.2
    ))
    
    fig.update_layout(
        title={
            'text': 'Model Accuracy Comparison',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': '#2c3e50'}
        },
        xaxis_title='Models',
        yaxis_title='Performance (%)',
        height=400,
        width=600,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#2c3e50', size=12),
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        ),
        margin=dict(l=50, r=100, t=80, b=50)
    )
    
    fig.update_xaxes(
        title_font=dict(color='#2c3e50', size=14),
        tickfont=dict(color='#2c3e50', size=12),
        showgrid=False
    )
    fig.update_yaxes(
        title_font=dict(color='#2c3e50', size=14),
        tickfont=dict(color='#2c3e50', size=12),
        showgrid=True,
        gridcolor='lightgray',
        gridwidth=0.5,
        range=[90, 100]  # Focus on the high accuracy range
    )
    
    return fig

def main():
    """Main Streamlit application"""
    
    # Title
    st.markdown('<h1 class="main-title">🛒 Customer Purchase Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-Powered E-Commerce Analytics</p>', unsafe_allow_html=True)
    
    # Load models
    models, scaler, label_encoder, metadata = load_models()
    
    if models is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["🎯 Prediction", "📊 Model Performance", "ℹ️ About"])
    
    if page == "🎯 Prediction":
        st.header("Customer Purchase Prediction")
        
        # Sample data loader
        col1, col2 = st.columns([3, 1])
        with col2:
            sample_data = load_sample_data()
            selected_sample = st.selectbox("Load Sample Data", ["None"] + list(sample_data.keys()))
        
        # Input form
        st.subheader("Enter Customer Features")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📊 Purchase History")
            num_orders = st.number_input("Number of Orders", min_value=0, value=sample_data[selected_sample]['NumOrders'] if selected_sample != "None" else 10, step=1)
            total_quantity = st.number_input("Total Quantity Purchased", min_value=0, value=sample_data[selected_sample]['TotalQuantity'] if selected_sample != "None" else 100, step=1)
            avg_quantity = st.number_input("Average Quantity per Order", min_value=0.0, value=float(sample_data[selected_sample]['AvgQuantity']) if selected_sample != "None" else 10.0, step=0.1)
            num_products = st.number_input("Number of Unique Products", min_value=0, value=sample_data[selected_sample]['NumProducts'] if selected_sample != "None" else 20, step=1)
        
        with col2:
            st.markdown("### 💰 Spending Behavior")
            avg_unit_price = st.number_input("Average Unit Price ($)", min_value=0.0, value=float(sample_data[selected_sample]['AvgUnitPrice']) if selected_sample != "None" else 5.0, step=0.1)
            total_spent = st.number_input("Total Amount Spent ($)", min_value=0.0, value=float(sample_data[selected_sample]['TotalSpent']) if selected_sample != "None" else 500.0, step=1.0)
            avg_order_value = st.number_input("Average Order Value ($)", min_value=0.0, value=float(sample_data[selected_sample]['AvgOrderValue']) if selected_sample != "None" else 50.0, step=1.0)
            spending_std = st.number_input("Spending Std Deviation", min_value=0.0, value=float(sample_data[selected_sample]['SpendingStd']) if selected_sample != "None" else 10.0, step=0.1)
        
        with col3:
            st.markdown("### 📈 Engagement Metrics")
            days_between = st.number_input("Days Between Purchases", min_value=0, value=sample_data[selected_sample]['DaysBetweenPurchases'] if selected_sample != "None" else 90, step=1)
            recency = st.number_input("Recency (Days Since Last Purchase)", min_value=0, value=sample_data[selected_sample]['Recency'] if selected_sample != "None" else 30, step=1)
            purchase_freq = st.number_input("Purchase Frequency", min_value=0.0, value=float(sample_data[selected_sample]['PurchaseFrequency']) if selected_sample != "None" else 0.2, step=0.01)
            country = st.selectbox("Country", ["United Kingdom", "France", "Germany", "Spain", "Netherlands", "Belgium", "Switzerland", "Portugal", "Australia", "Norway"])
        
        # Predict button
        if st.button("🔮 Predict Purchase Behavior", use_container_width=True):
            # Prepare features
            features = {
                'NumOrders': num_orders,
                'TotalQuantity': total_quantity,
                'AvgQuantity': avg_quantity,
                'AvgUnitPrice': avg_unit_price,
                'TotalSpent': total_spent,
                'AvgOrderValue': avg_order_value,
                'SpendingStd': spending_std,
                'DaysBetweenPurchases': days_between,
                'Recency': recency,
                'NumProducts': num_products,
                'PurchaseFrequency': purchase_freq,
                'Country': country
            }
            
            # Make predictions
            predictions = make_prediction(features.copy(), models, scaler, label_encoder)
            
            # Display results
            st.markdown("---")
            st.subheader("🎯 Prediction Results")
            
            # Best model prediction
            best_model_name = metadata['best_model']
            best_pred = predictions[best_model_name]
            
            if best_pred['prediction'] == 1:
                st.markdown(f"""
                <div class="prediction-box will-purchase">
                    <h2 style="color: white; font-family: 'Segoe UI', sans-serif; margin-bottom: 15px;">✅ WILL PURCHASE</h2>
                    <p style="font-size: 1.5rem; color: white; margin-bottom: 10px;">High-Value Customer</p>
                    <p style="font-size: 2rem; font-weight: bold; color: white;">{best_pred['probability'][1]*100:.1f}% Confidence</p>
                    <p style="font-size: 1rem; color: rgba(255,255,255,0.9); margin-top: 10px;">Predicted by: {best_model_name}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box no-purchase">
                    <h2 style="color: white; font-family: 'Segoe UI', sans-serif; margin-bottom: 15px;">❌ NO PURCHASE</h2>
                    <p style="font-size: 1.5rem; color: white; margin-bottom: 10px;">Low-Value Customer</p>
                    <p style="font-size: 2rem; font-weight: bold; color: white;">{best_pred['probability'][0]*100:.1f}% Confidence</p>
                    <p style="font-size: 1rem; color: rgba(255,255,255,0.9); margin-top: 10px;">Predicted by: {best_model_name}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # All model predictions
            st.subheader("All Model Predictions")
            
            cols = st.columns(3)
            for idx, (model_name, pred_data) in enumerate(predictions.items()):
                with cols[idx]:
                    is_best = model_name == best_model_name
                    card_class = "metric-card best-model" if is_best else "metric-card"
                    
                    result = "Will Purchase" if pred_data['prediction'] == 1 else "No Purchase"
                    # Fix confidence calculation - use max probability for the predicted class
                    if pred_data['prediction'] == 1:
                        confidence = pred_data['probability'][1] * 100  # Probability of "Will Purchase"
                    else:
                        confidence = pred_data['probability'][0] * 100  # Probability of "No Purchase"
                    
                    # Color coding for prediction result
                    result_color = "#28a745" if pred_data['prediction'] == 1 else "#dc3545"
                    result_icon = "✅" if pred_data['prediction'] == 1 else "❌"
                    
                    st.markdown(f"""
                    <div class="{card_class}">
                        <h3 style="color: #2c3e50 !important; font-family: 'Segoe UI', sans-serif !important;">
                            {model_name} {'⭐' if is_best else ''}
                        </h3>
                        <p style="color: {result_color} !important; font-weight: bold; font-size: 1.2rem;">
                            {result_icon} <strong>{result}</strong>
                        </p>
                        <p style="color: #495057 !important; font-size: 1.1rem;">
                            <strong>Confidence:</strong> <span style="color: #007bff; font-weight: bold;">{confidence:.1f}%</span>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
    
    elif page == "📊 Model Performance":
        st.header("Model Performance Dashboard")
        
        # Performance metrics
        st.subheader("Performance Metrics Comparison")
        
        model_scores = metadata['model_scores']
        
        # Create DataFrame for display
        metrics_df = pd.DataFrame({
            model: {
                'Accuracy': f"{scores['accuracy']:.4f}",
                'Precision': f"{scores['precision']:.4f}",
                'Recall': f"{scores['recall']:.4f}",
                'F1 Score': f"{scores['f1_score']:.4f}",
                'AUC Score': f"{scores['auc_score']:.4f}",
                'MAE': f"{scores['mae']:.4f}",
                'RMSE': f"{scores['rmse']:.4f}"
            }
            for model, scores in model_scores.items()
        }).T
        
        # Style the dataframe
        st.markdown("""
        <style>
        .dataframe {
            background-color: white !important;
            color: #2c3e50 !important;
        }
        .dataframe th {
            background-color: #f8f9fa !important;
            color: #2c3e50 !important;
            font-weight: bold !important;
        }
        .dataframe td {
            color: #2c3e50 !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        st.dataframe(
            metrics_df, 
            use_container_width=True,
            height=200
        )
        
        # Best model highlight
        best_model = metadata['best_model']
        st.success(f"🏆 Best Model: **{best_model}** (F1 Score: {model_scores[best_model]['f1_score']:.4f})")
        
        # Performance charts
        st.subheader("📊 Visual Performance Analysis")
        
        # Add explanation for error metrics
        st.info("""
        **Error Metrics Explanation:**
        - **MAE (Mean Absolute Error)**: Average absolute difference between predicted probabilities and actual values
        - **RMSE (Root Mean Square Error)**: Square root of average squared differences
        - **Lower values indicate better model performance**
        - Values shown in per-mille (‰) for better visualization
        """)
        
        # Create two columns for the charts
        col1, col2 = st.columns(2)
        
        with col1:
            # MAE and RMSE chart (like the provided image)
            fig_error = create_performance_charts(metadata)
            st.plotly_chart(fig_error, use_container_width=True)
        
        with col2:
            # Accuracy comparison chart
            fig_accuracy = create_accuracy_comparison_chart(metadata)
            st.plotly_chart(fig_accuracy, use_container_width=True)
        
        # Confusion Matrix Section
        st.subheader("🔍 Confusion Matrix")
        
        selected_model = st.selectbox("Select Model for Confusion Matrix", list(model_scores.keys()))
        
        # Center the confusion matrix
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            cm = model_scores[selected_model]['confusion_matrix']
            
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=['No Purchase', 'Will Purchase'],
                y=['No Purchase', 'Will Purchase'],
                colorscale='Blues',
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 20, "color": "white"}
            ))
            
            fig_cm.update_layout(
                title=f'Confusion Matrix - {selected_model}',
                title_font=dict(color='#2c3e50', size=18),
                xaxis_title='Predicted',
                yaxis_title='Actual',
                height=450,
                width=450,
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(color='#2c3e50')
            )
            
            fig_cm.update_xaxes(title_font=dict(color='#2c3e50'), tickfont=dict(color='#2c3e50'))
            fig_cm.update_yaxes(title_font=dict(color='#2c3e50'), tickfont=dict(color='#2c3e50'))
            
            st.plotly_chart(fig_cm, use_container_width=True)
        
        # Add interpretation below the matrix
        st.markdown("""
        **Confusion Matrix Interpretation:**
        - **True Negatives (Top-Left)**: Correctly predicted "No Purchase"
        - **False Positives (Top-Right)**: Incorrectly predicted "Will Purchase" 
        - **False Negatives (Bottom-Left)**: Incorrectly predicted "No Purchase"
        - **True Positives (Bottom-Right)**: Correctly predicted "Will Purchase"
        """)
    
    else:  # About page
        st.header("About This Application")
        
        st.markdown("""
        ### 🎯 Project Overview
        This application predicts customer purchase behavior in e-commerce using machine learning.
        
        ### 📊 Dataset
        - **Source**: E-Commerce Transaction Data
        - **Features**: Customer purchase history, spending patterns, engagement metrics
        - **Target**: Binary classification (Will Purchase / No Purchase)
        
        ### 🤖 Models Used
        1. **Random Forest Classifier**: Ensemble learning method
        2. **Logistic Regression**: Linear classification model
        3. **Artificial Neural Network (ANN)**: Deep learning approach
        
        ### 📈 Features
        - Real-time customer purchase prediction
        - Multiple model comparison
        - Interactive dashboard with performance metrics
        - Sample data for quick testing
        
        ### 🎨 Design
        - **Font**: Bebas Neue (Custom Typography)
        - **Theme**: Light, Modern UI
        - **Framework**: Streamlit + Plotly
        
        ### 👨‍💻 Technical Stack
        - Python 3.x
        - Scikit-learn
        - TensorFlow/Keras
        - Streamlit
        - Plotly
        - Pandas & NumPy
        """)

if __name__ == "__main__":
    main()