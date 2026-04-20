# Project Information: Engineered Random Forest from Scratch

## 👨‍💻 About This Project
I developed this project to demonstrate my capability in bridge the gap between **Data Structures & Algorithms (DSA)** and **Machine Learning**. While modern libraries like Scikit-Learn provide robust implementations of these models, I believe that a true understanding of ML comes from being able to build the underlying engines from first principles.

This project is a high-performance implementation of a **Decision Tree** and a **Random Forest** classifier, written in pure Python and NumPy. It avoids using any high-level modeling libraries, ensuring that every logic gate, recursive split, and ensemble vote is manually engineered.

## 💡 My Motivation
My primary motivation for this project was to move beyond "black-box" machine learning. I wanted to:
1.  **Prove Technical Depth**: By implementing recursive tree construction, I can demonstrate my mastery over recursive data structures and algorithmic complexity.
2.  **Understand Optimization**: Implementing Gini Impurity and Information Gain calculations manually allowed me to optimize the "search for the best split" problem, which is at the heart of tree-based models.
3.  **Demonstrate Ensemble Logic**: Building a Random Forest taught me the nuances of Bagging (Bootstrap Aggregating) and how feature randomness de-correlates trees to reduce variance.

## 🛠️ Step-by-Step Implementation Detail

### Step 1: Designing the Recursive Node Structure
I started by defining a `Node` class. Unlike a simple binary search tree, an ML decision tree node needs to store the feature index and threshold used for splitting, as well as references to its children or a leaf value. This is the foundation of the recursive structure.

### Step 2: Implementing the Impurity Metric
I chose **Gini Impurity** as the splitting criterion. I implemented a function to calculate the impurity of a dataset based on the probability distribution of classes. This required efficient NumPy array manipulations to ensure the calculation remains fast even as the tree grows.

### Step 3: Recursive Tree Growth
The `fit` method of my `DecisionTree` is the core algorithm. It recursively:
- Checks stopping criteria (max depth, min samples).
- Iterates through features and thresholds to find the "best split" (maximum Information Gain).
- Partitions the data and spawns child nodes.
- Assigns majority class values to leaf nodes.

### Step 4: Ensemble Engineering (The Forest)
To build the `RandomForest`, I implemented **Bagging**. For each tree, I generate a bootstrap sample (random sampling with replacement). I also ensured that each tree only considers a random subset of features at each split, which is the key differentiator between a standard ensemble and a true Random Forest.

### Step 5: Decision Logic & Voting
I implemented a majority voting system where each tree in the forest casts a "vote" for a class, and the final prediction is determined by the most frequent vote across the ensemble.

### Step 6: Custom Metrics
To verify the model without using external tools, I implemented my own accuracy, precision, and recall functions to ensure the model's performance is objectively measured.

## 🧪 How to Test and Verify

To verify the integrity and performance of my implementation, follow these steps:

### 1. Environment Setup
Ensure you have Python installed. I recommend using a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Benchmarking Suite
I have provided a `main.py` script that loads the Breast Cancer dataset, trains the custom models, and compares them against Scikit-Learn.
```bash
python3 main.py
```

### 3. Analyze the Output
The script will output:
- **Decision Tree Accuracy**: Should be around 90-92%.
- **Random Forest Accuracy**: Should be around 94-96%.
- **Comparison**: You will see that my custom Random Forest performs almost identically to the industry-standard Scikit-Learn version, proving the correctness of the implementation.

### 4. Code Inspection
- Navigate to `core/decision_tree.py` to inspect the recursive splitting logic.
- Navigate to `core/random_forest.py` to see the bootstrap sampling and ensemble voting.
