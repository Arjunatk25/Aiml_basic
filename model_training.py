import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import main as preprocess_data

class CustomerPurchasePredictor:
    def __init__(self):
        self.models = {}
        self.model_scores = {}
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train multiple models and evaluate performance"""
        
        # Initialize models
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100, 
                random_state=42, 
                max_depth=10,
                min_samples_split=5
            ),
            'Logistic Regression': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                C=1.0
            ),
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                random_state=42,
                max_iter=500,
                alpha=0.01
            )
        }
        
        print("Training models...")
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate classification metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_pred_proba)
            
            # Calculate regression-style error metrics using probabilities
            mae = mean_absolute_error(y_test, y_pred_proba)
            rmse = math.sqrt(mean_squared_error(y_test, y_pred_proba))
            
            # Store model and scores
            self.models[name] = model
            self.model_scores[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc_score': auc,
                'mae': mae,
                'rmse': rmse,
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    
    def get_best_model(self):
        """Get the best performing model based on F1 score"""
        best_model_name = max(self.model_scores.keys(), 
                            key=lambda x: self.model_scores[x]['f1_score'])
        return best_model_name, self.models[best_model_name]
    
    def save_models(self, filepath_prefix='models/'):
        """Save all trained models and preprocessing objects"""
        import os
        os.makedirs('models', exist_ok=True)
        
        # Save individual models
        for name, model in self.models.items():
            filename = f"{filepath_prefix}{name.lower().replace(' ', '_')}_model.pkl"
            with open(filename, 'wb') as f:
                pickle.dump(model, f)
        
        # Save preprocessing objects
        with open(f"{filepath_prefix}scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        
        with open(f"{filepath_prefix}label_encoder.pkl", 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save model scores and metadata
        metadata = {
            'model_scores': self.model_scores,
            'feature_names': self.feature_names,
            'best_model': self.get_best_model()[0]
        }
        
        with open(f"{filepath_prefix}metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"Models saved successfully!")
    
    def load_models(self, filepath_prefix='models/'):
        """Load trained models and preprocessing objects"""
        
        # Load individual models
        model_files = {
            'Random Forest': 'random_forest_model.pkl',
            'Logistic Regression': 'logistic_regression_model.pkl',
            'Neural Network': 'neural_network_model.pkl'
        }
        
        for name, filename in model_files.items():
            try:
                with open(f"{filepath_prefix}{filename}", 'rb') as f:
                    self.models[name] = pickle.load(f)
            except FileNotFoundError:
                print(f"Model file {filename} not found")
        
        # Load preprocessing objects
        try:
            with open(f"{filepath_prefix}scaler.pkl", 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open(f"{filepath_prefix}label_encoder.pkl", 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            with open(f"{filepath_prefix}metadata.pkl", 'rb') as f:
                metadata = pickle.load(f)
                self.model_scores = metadata['model_scores']
                self.feature_names = metadata['feature_names']
        
        except FileNotFoundError as e:
            print(f"Preprocessing file not found: {e}")
    
    def predict(self, features, model_name=None):
        """Make prediction using specified model or best model"""
        
        if model_name is None:
            model_name = self.get_best_model()[0]
        
        model = self.models[model_name]
        
        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        return prediction, probability

def main():
    """Main training pipeline"""
    
    print("Starting model training pipeline...")
    
    # Preprocess data
    X_train, X_test, y_train, y_test, scaler, label_encoder, feature_names = preprocess_data()
    
    # Initialize predictor
    predictor = CustomerPurchasePredictor()
    predictor.scaler = scaler
    predictor.label_encoder = label_encoder
    predictor.feature_names = feature_names
    
    # Train models
    predictor.train_models(X_train, X_test, y_train, y_test)
    
    # Print detailed results
    print("\n" + "="*50)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*50)
    
    for name, scores in predictor.model_scores.items():
        print(f"\n{name}:")
        print(f"  Accuracy:  {scores['accuracy']:.4f}")
        print(f"  Precision: {scores['precision']:.4f}")
        print(f"  Recall:    {scores['recall']:.4f}")
        print(f"  F1 Score:  {scores['f1_score']:.4f}")
        print(f"  AUC Score: {scores['auc_score']:.4f}")
    
    # Get best model
    best_model_name, best_model = predictor.get_best_model()
    print(f"\nBest Model: {best_model_name}")
    print(f"Best F1 Score: {predictor.model_scores[best_model_name]['f1_score']:.4f}")
    
    # Save models
    predictor.save_models()
    
    return predictor

if __name__ == "__main__":
    predictor = main()