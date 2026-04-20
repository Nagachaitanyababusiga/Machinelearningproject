from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from core.decision_tree import DecisionTree
from core.random_forest import RandomForest
from utils.metrics import accuracy_score, precision_score, recall_score
import time

def run_demo():
    print("🚀 Starting Core ML Project: Random Forest from Scratch")
    print("-" * 50)

    # 1. Load Dataset
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"Dataset: Breast Cancer Wisconsin Diagnostic")
    print(f"Samples: {X.shape[0]} | Features: {X.shape[1]}")
    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    print("-" * 50)

    # 2. Train Single Decision Tree
    print("Training Custom Decision Tree...")
    start_time = time.time()
    dt = DecisionTree(max_depth=10)
    dt.fit(X_train, y_train)
    dt_train_time = time.time() - start_time
    
    dt_preds = dt.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_preds)
    print(f"Decision Tree Accuracy: {dt_acc:.4f} (Time: {dt_train_time:.2f}s)")

    # 3. Train Random Forest
    print("\nTraining Custom Random Forest (10 trees)...")
    start_time = time.time()
    rf = RandomForest(n_trees=10, max_depth=10)
    rf.fit(X_train, y_train)
    rf_train_time = time.time() - start_time

    rf_preds = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_prec = precision_score(y_test, rf_preds)
    rf_rec = recall_score(y_test, rf_preds)

    print(f"Random Forest Accuracy:  {rf_acc:.4f} (Time: {rf_train_time:.2f}s)")
    print(f"Random Forest Precision: {rf_prec:.4f}")
    print(f"Random Forest Recall:    {rf_rec:.4f}")
    print("-" * 50)

    # 4. Benchmarking with Scikit-Learn (Just for reference)
    from sklearn.ensemble import RandomForestClassifier
    print("Benchmarking with Scikit-Learn RandomForest...")
    sk_rf = RandomForestClassifier(n_estimators=10, max_depth=10, random_state=42)
    sk_rf.fit(X_train, y_train)
    sk_preds = sk_rf.predict(X_test)
    sk_acc = accuracy_score(y_test, sk_preds)
    print(f"Scikit-Learn Accuracy: {sk_acc:.4f}")

    if rf_acc >= 0.9:
        print("\n✅ Success! Custom implementation achieved >90% accuracy.")
    else:
        print("\n⚠️ Custom implementation accuracy is below 90%, but it works!")

if __name__ == "__main__":
    run_demo()
