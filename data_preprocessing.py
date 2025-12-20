import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(file_path):
    """Load and preprocess the e-commerce dataset"""
    
    # Load data with proper encoding
    df = pd.read_csv(file_path, encoding='latin-1')
    
    print(f"Original dataset shape: {df.shape}")
    
    # Remove rows with missing CustomerID (can't identify customer behavior)
    df = df.dropna(subset=['CustomerID'])
    
    # Remove cancelled transactions (negative quantities)
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]
    
    # Convert InvoiceDate to datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # Create total amount per transaction
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    
    print(f"After cleaning: {df.shape}")
    
    return df

def create_customer_features(df):
    """Create customer-level features for purchase prediction"""
    
    # Group by customer to create features
    customer_features = df.groupby('CustomerID').agg({
        'InvoiceNo': 'nunique',  # Number of unique orders
        'Quantity': ['sum', 'mean'],  # Total and average quantity
        'UnitPrice': 'mean',  # Average unit price
        'TotalAmount': ['sum', 'mean', 'std'],  # Total, average, and std of spending
        'InvoiceDate': ['min', 'max'],  # First and last purchase dates
        'StockCode': 'nunique',  # Number of unique products
        'Country': 'first'  # Customer country
    }).reset_index()
    
    # Flatten column names
    customer_features.columns = [
        'CustomerID', 'NumOrders', 'TotalQuantity', 'AvgQuantity', 
        'AvgUnitPrice', 'TotalSpent', 'AvgOrderValue', 'SpendingStd',
        'FirstPurchase', 'LastPurchase', 'NumProducts', 'Country'
    ]
    
    # Calculate days between first and last purchase
    customer_features['DaysBetweenPurchases'] = (
        customer_features['LastPurchase'] - customer_features['FirstPurchase']
    ).dt.days
    
    # Calculate recency (days since last purchase from dataset max date)
    max_date = df['InvoiceDate'].max()
    customer_features['Recency'] = (
        max_date - customer_features['LastPurchase']
    ).dt.days
    
    # Fill NaN in SpendingStd with 0 (customers with only one purchase)
    customer_features['SpendingStd'] = customer_features['SpendingStd'].fillna(0)
    
    # Create purchase frequency (orders per day)
    customer_features['PurchaseFrequency'] = customer_features['NumOrders'] / (
        customer_features['DaysBetweenPurchases'] + 1
    )
    
    return customer_features

def create_target_variable(customer_features, threshold_percentile=50):
    """Create binary target variable based on customer value"""
    
    # Create a customer value score based on multiple factors
    customer_features['CustomerValue'] = (
        customer_features['TotalSpent'] * 0.4 +
        customer_features['NumOrders'] * customer_features['AvgOrderValue'] * 0.3 +
        customer_features['NumProducts'] * 10 * 0.2 +
        (1 / (customer_features['Recency'] + 1)) * 1000 * 0.1
    )
    
    # Create binary target: 1 for high-value customers, 0 for low-value
    threshold = np.percentile(customer_features['CustomerValue'], threshold_percentile)
    customer_features['WillPurchase'] = (customer_features['CustomerValue'] > threshold).astype(int)
    
    return customer_features

def prepare_features_for_ml(customer_features):
    """Prepare features for machine learning"""
    
    # Select features for ML
    feature_columns = [
        'NumOrders', 'TotalQuantity', 'AvgQuantity', 'AvgUnitPrice',
        'TotalSpent', 'AvgOrderValue', 'SpendingStd', 'DaysBetweenPurchases',
        'Recency', 'NumProducts', 'PurchaseFrequency', 'Country'
    ]
    
    ml_data = customer_features[feature_columns + ['WillPurchase']].copy()
    
    # Handle infinite values
    ml_data = ml_data.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN values
    numeric_columns = ml_data.select_dtypes(include=[np.number]).columns
    ml_data[numeric_columns] = ml_data[numeric_columns].fillna(ml_data[numeric_columns].median())
    
    # Encode categorical variables
    le = LabelEncoder()
    ml_data['Country_encoded'] = le.fit_transform(ml_data['Country'])
    
    # Select final features
    final_features = [
        'NumOrders', 'TotalQuantity', 'AvgQuantity', 'AvgUnitPrice',
        'TotalSpent', 'AvgOrderValue', 'SpendingStd', 'DaysBetweenPurchases',
        'Recency', 'NumProducts', 'PurchaseFrequency', 'Country_encoded'
    ]
    
    X = ml_data[final_features]
    y = ml_data['WillPurchase']
    
    return X, y, le, final_features

def main():
    """Main preprocessing pipeline"""
    
    # Load and preprocess data
    df = load_and_preprocess_data('DataSet/data.csv')
    
    # Create customer features
    customer_features = create_customer_features(df)
    
    # Create target variable
    customer_features = create_target_variable(customer_features)
    
    # Prepare features for ML
    X, y, label_encoder, feature_names = prepare_features_for_ml(customer_features)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set shape: {X_train_scaled.shape}")
    print(f"Test set shape: {X_test_scaled.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder, feature_names

if __name__ == "__main__":
    main()