import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load the breast cancer dataset and prepare it for training"""
    print("📊 Loading Breast Cancer dataset...")
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"✅ Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"📈 Training set: {X_train.shape[0]} samples")
    print(f"🧪 Test set: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test

def create_base_learners():
    """Create three diverse base learners"""
    print("\n🤖 Creating base learners...")
    
    base_learners = [
        ('random_forest', RandomForestClassifier(n_estimators=100, random_state=42)),
        ('logistic_regression', LogisticRegression(random_state=42, max_iter=1000)),
        ('svm', SVC(probability=True, random_state=42))
    ]
    
    print("✅ Base learners created:")
    print("   🌳 Random Forest (Tree-based)")
    print("   📈 Logistic Regression (Linear)")
    print("   🎯 Support Vector Machine (SVM)")
    
    return base_learners

def create_stacking_ensemble(base_learners):
    """Create the stacking ensemble with meta-learner"""
    print("\n🏗️ Building Stacking Ensemble...")
    
    # Meta-learner (the final decision maker)
    meta_learner = LogisticRegression(random_state=42)
    
    # Create stacking classifier with 5-fold cross-validation
    stacking_clf = StackingClassifier(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=5,  # 5-fold cross-validation for blending
        stack_method='predict_proba',  # Use probabilities for better performance
        n_jobs=-1  # Use all CPU cores
    )
    
    print("✅ Stacking ensemble created with:")
    print("   🔄 5-fold cross-validation")
    print("   🧠 Logistic Regression as meta-learner")
    
    return stacking_clf

def evaluate_models(models, X_train, X_test, y_train, y_test):
    """Train and evaluate all models"""
    print("\n🚀 Training and evaluating models...")
    
    results = {}
    
    for name, model in models.items():
        print(f"\n⏳ Training {name}...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {
            'accuracy': accuracy,
            'f1_score': f1,
            'model': model
        }
        
        print(f"✅ {name} completed!")
        print(f"   📊 Accuracy: {accuracy:.4f}")
        print(f"   🎯 F1 Score: {f1:.4f}")
    
    return results

def create_comparison_table(results):
    """Create a performance comparison table"""
    print("\n📋 Performance Comparison Table:")
    print("=" * 60)
    print(f"{'Model':<25} {'Accuracy':<12} {'F1 Score':<12}")
    print("=" * 60)
    
    comparison_data = []
    for name, metrics in results.items():
        accuracy = metrics['accuracy']
        f1_score = metrics['f1_score']
        print(f"{name:<25} {accuracy:<12.4f} {f1_score:<12.4f}")
        comparison_data.append({
            'Model': name,
            'Accuracy': accuracy,
            'F1_Score': f1_score
        })
    
    print("=" * 60)
    
    # Find best performing model
    best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
    print(f"\n🏆 Best performing model: {best_model}")
    print(f"   📊 Accuracy: {results[best_model]['accuracy']:.4f}")
    print(f"   🎯 F1 Score: {results[best_model]['f1_score']:.4f}")
    
    return pd.DataFrame(comparison_data)

def main():
    """Main function to run the complete stacking ensemble pipeline"""
    print("🎯 Stacking Ensemble Learning Implementation")
    print("=" * 50)
    
    # Step 1: Load and prepare data
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    
    # Step 2: Create base learners
    base_learners = create_base_learners()
    
    # Step 3: Create stacking ensemble
    stacking_ensemble = create_stacking_ensemble(base_learners)
    
    # Step 4: Prepare all models for comparison
    models = {
        'Random Forest': base_learners[0][1],
        'Logistic Regression': base_learners[1][1],
        'SVM': base_learners[2][1],
        'Stacking Ensemble': stacking_ensemble
    }
    
    # Step 5: Evaluate all models
    results = evaluate_models(models, X_train, X_test, y_train, y_test)
    
    # Step 6: Create comparison table
    comparison_df = create_comparison_table(results)
    
    # Step 7: Save results to CSV
    comparison_df.to_csv('performance_comparison.csv', index=False)
    print(f"\n💾 Results saved to 'performance_comparison.csv'")
    
    print("\n🎉 Stacking Ensemble Implementation Complete!")
    print("✅ All models trained and evaluated successfully!")

if __name__ == "__main__":
    main()