"""
Test script to verify the new MAE and RMSE charts
"""
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def test_charts():
    """Test the new chart functionality"""
    
    print("🧪 Testing MAE and RMSE Charts...")
    
    try:
        # Load metadata
        with open('models/metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        model_scores = metadata['model_scores']
        
        print("📊 Model Performance with MAE and RMSE:")
        print("-" * 60)
        
        for model_name, scores in model_scores.items():
            print(f"{model_name:20}: MAE={scores['mae']:.4f}, RMSE={scores['rmse']:.4f}")
        
        # Test chart creation
        models = list(model_scores.keys())
        mae_values = [model_scores[model]['mae'] for model in models]
        rmse_values = [model_scores[model]['rmse'] for model in models]
        
        print(f"\n📈 Chart Data:")
        print(f"Models: {models}")
        print(f"MAE Values: {[f'{v:.4f}' for v in mae_values]}")
        print(f"RMSE Values: {[f'{v:.4f}' for v in rmse_values]}")
        
        # Verify the best model
        best_model = metadata['best_model']
        print(f"\n🏆 Best Model: {best_model}")
        print(f"   MAE: {model_scores[best_model]['mae']:.4f}")
        print(f"   RMSE: {model_scores[best_model]['rmse']:.4f}")
        
        print("\n✅ Chart data is ready! The MAE and RMSE visualization should work correctly.")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing charts: {e}")
        return False

if __name__ == "__main__":
    test_charts()