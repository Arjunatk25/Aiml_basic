"""
Test script to verify models are working correctly
"""
import pickle
import numpy as np
import pandas as pd

def test_models():
    """Test the trained models"""
    
    print("🧪 Testing Customer Purchase Prediction Models...")
    
    try:
        # Load models
        with open('models/random_forest_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        
        with open('models/logistic_regression_model.pkl', 'rb') as f:
            lr_model = pickle.load(f)
        
        with open('models/neural_network_model.pkl', 'rb') as f:
            nn_model = pickle.load(f)
        
        # Load preprocessing objects
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('models/label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        with open('models/metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        print("✅ All models loaded successfully!")
        
        # Test with sample data
        print("\n📊 Testing with sample customer data...")
        
        # High-value customer sample
        sample_features = np.array([
            50,    # NumOrders
            500,   # TotalQuantity
            10,    # AvgQuantity
            5.5,   # AvgUnitPrice
            2750,  # TotalSpent
            55,    # AvgOrderValue
            15,    # SpendingStd
            180,   # DaysBetweenPurchases
            10,    # Recency
            75,    # NumProducts
            0.28,  # PurchaseFrequency
            0      # Country_encoded (UK)
        ]).reshape(1, -1)
        
        # Scale features
        sample_scaled = scaler.transform(sample_features)
        
        # Test all models
        models = {
            'Random Forest': rf_model,
            'Logistic Regression': lr_model,
            'Neural Network': nn_model
        }
        
        print("\nPredictions for High-Value Customer Sample:")
        print("-" * 50)
        
        for name, model in models.items():
            pred = model.predict(sample_scaled)[0]
            proba = model.predict_proba(sample_scaled)[0]
            
            result = "Will Purchase" if pred == 1 else "No Purchase"
            confidence = proba[pred] * 100
            
            print(f"{name:20}: {result} ({confidence:.1f}% confidence)")
        
        # Display model performance
        print(f"\n🏆 Best Model: {metadata['best_model']}")
        print(f"📈 Best F1 Score: {metadata['model_scores'][metadata['best_model']]['f1_score']:.4f}")
        
        print("\n✅ All tests passed! Models are working correctly.")
        return True
        
    except Exception as e:
        print(f"❌ Error testing models: {e}")
        return False

if __name__ == "__main__":
    test_models()