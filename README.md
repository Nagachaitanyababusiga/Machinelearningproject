# Core ML: High-Performance Random Forest from Scratch

This repository contains a professional-grade implementation of a **Decision Tree** and **Random Forest** classifier, built entirely from scratch using Python and NumPy. This project was developed to demonstrate strong **algorithmic thinking**, **Data Structures & Algorithms (DSA)** proficiency, and a deep understanding of **Core Machine Learning** principles without relying on high-level libraries for model logic.

## 🎯 Key Learning Objectives
- **Recursive Data Structures**: Implementing the Decision Tree as a recursive node-based structure.
- **Complexity Analysis**: Understanding the $O(n \cdot \log n \cdot m)$ time complexity of tree construction.
- **Ensemble Logic**: Implementing Bagging (Bootstrap Aggregating) to reduce variance and improve model robustness.
- **Impurity Metrics**: Custom implementation of Gini Impurity for optimal feature splitting.

## 🏗️ Project Structure
```text
├── core/
│   ├── decision_tree.py  # Recursive Decision Tree Implementation
│   └── random_forest.py  # Bagging Ensemble Implementation
├── utils/
│   └── metrics.py        # Custom Accuracy, Precision, Recall functions
├── main.py               # Demo and Benchmarking script
└── README.md             # Project Documentation
```

## 🧠 Algorithmic Deep Dive

### 1. Decision Tree (The Recursive Core)
The `DecisionTree` is implemented using a greedy, recursive splitting approach. At each node, the algorithm searches for the feature and threshold that maximizes the **Information Gain** (measured by the reduction in **Gini Impurity**).

- **Stopping Criteria**: Maximum depth, minimum samples per split, or pure nodes (single class).
- **Time Complexity**: $O(n_{samples} \cdot n_{features} \cdot \log n_{samples})$ for balanced trees.
- **Space Complexity**: $O(n_{nodes})$ to store the tree structure.

### 2. Random Forest (The Ensemble)
The `RandomForest` aggregates multiple `DecisionTree` instances to create a more powerful model. It utilizes:
- **Bagging**: Each tree is trained on a random bootstrap sample (with replacement) of the training data.
- **Feature Randomness**: Each split only considers a random subset of features to ensure tree diversity (de-correlation).

## 🚀 Getting Started

### Prerequisites
- Python 3.x
- NumPy, Pandas, Scikit-Learn (for dataset loading only), Matplotlib

### Installation
```bash
pip install -r requirements.txt
```

### Running the Demo
The `main.py` script trains both the custom Decision Tree and Random Forest on the **Breast Cancer Wisconsin Diagnostic** dataset and compares the performance.

```bash
python main.py
```

## 📊 Evaluation
The custom implementation typically achieves **>90% accuracy** on standard classification tasks, comparable to industry-standard libraries like Scikit-Learn, proving the robustness of the underlying logic.

---
*Created for ML Intern Role candidates to demonstrate technical depth and algorithmic mastery.*
