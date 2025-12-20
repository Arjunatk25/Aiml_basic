"""
Test confidence calculation to verify it's working correctly
"""
import pickle
import numpy as np

def test_confidence_calculation():
    """Test the confidence calculation with sample data"""
    
    print("🧪 Testing Confidence Calculation...")
    
    try:
        # Load models and preprocessing objects
        with open('models/random_forest_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        
        with open('models/neural_network_model.pkl', 'rb') as f:
            nn_model = pickle.load(f)
        
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Test with sample data
        sample_features = np.array([
            10,    # NumOrders
            100,   # TotalQuantity
            10,    # AvgQuantity
            5.0,   # AvgUnitPrice
            500,   # TotalSpent
            50,    # AvgOrderValue
            10,    # SpendingStd
            90,    # DaysBetweenPurchases
            30,    # Recency
            20,    # NumProducts
            0.2,   # PurchaseFrequency
            0      # Country_encoded
        ]).reshape(1, -1)
        
        # Scale features
        sample_scaled = scaler.transform(sample_features)
        
        models = {
            'Random Forest': rf_model,
            'Neural Network': nn_model
        }
        
        print("\n📊 Testing Confidence Calculations:")
        print("-" * 60)
        
        for name, model in models.items():
            pred = model.predict(sample_scaled)[0]
            proba = model.predict_proba(sample_scaled)[0]
            
            print(f"\n{name}:")
            print(f"  Prediction: {pred}")
            print(f"  Probabilities: [No Purchase: {proba[0]:.4f}, Will Purchase: {proba[1]:.4f}]")
            
            # Test both calculation methods
            old_method = proba[pred] * 100
            
            if pred == 1:
                new_method = proba[1] * 100
                result = "Will Purchase"
            else:
                new_method = proba[0] * 100
                result = "No Purchase"
            
            print(f"  Result: {result}")
            print(f"  Old Confidence Calc: {old_method:.1f}%")
            print(f"  New Confidence Calc: {new_method:.1f}%")
            print(f"  Are they equal? {abs(old_method - new_method) < 0.001}")
        
        print("\n✅ Confidence calculation test completed!")
        print("\nNote: The calculations should be the same, but the new method is more explicit.")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing confidence: {e}")
        return False

if __name__ == "__main__":
    test_confidence_calculation()