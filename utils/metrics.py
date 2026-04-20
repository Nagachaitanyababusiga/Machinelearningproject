import numpy as np

def accuracy_score(y_true, y_pred):
    """Calculate the proportion of correct predictions."""
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    return accuracy

def precision_score(y_true, y_pred, average='macro'):
    """Calculate precision score."""
    labels = np.unique(y_true)
    precisions = []
    
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        if tp + fp == 0:
            precisions.append(0)
        else:
            precisions.append(tp / (tp + fp))
            
    if average == 'macro':
        return np.mean(precisions)
    return precisions

def recall_score(y_true, y_pred, average='macro'):
    """Calculate recall score."""
    labels = np.unique(y_true)
    recalls = []
    
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        if tp + fn == 0:
            recalls.append(0)
        else:
            recalls.append(tp / (tp + fn))
            
    if average == 'macro':
        return np.mean(recalls)
    return recalls
