import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

df = pd.read_csv("data_metrics.csv")
df.head()


# Переводимо ймовірності → класи
df["model_RF_class"] = (df["model_RF"] >= 0.5).astype(int)
df["model_LR_class"] = (df["model_LR"] >= 0.5).astype(int)

# ---------------------------------------------------------
# 2. Функції для пошуку TP, FP, FN, TN
# ---------------------------------------------------------
def find_TP(y_true, y_pred):
    return np.sum((y_true == 1) & (y_pred == 1))

def find_FN(y_true, y_pred):
    return np.sum((y_true == 1) & (y_pred == 0))

def find_FP(y_true, y_pred):
    return np.sum((y_true == 0) & (y_pred == 1))

def find_TN(y_true, y_pred):
    return np.sum((y_true == 0) & (y_pred == 0))


def find_conf_matrix_values(y_true, y_pred):
    TP = find_TP(y_true, y_pred)
    FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred)
    TN = find_TN(y_true, y_pred)
    return TP, FN, FP, TN



def komolov_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP],
                     [FN, TP]])



def komolov_accuracy_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + TN + FP + FN)



def komolov_recall_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN)



def komolov_precision_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP)



def komolov_f1_score(y_true, y_pred):
    precision = komolov_precision_score(y_true, y_pred)
    recall = komolov_recall_score(y_true, y_pred)
    return 2 * precision * recall / (precision + recall)



y = df.actual_label
rf = df.model_RF_class
lr = df.model_LR_class

assert np.array_equal(
    komolov_confusion_matrix(y, rf),
    confusion_matrix(y, rf)
), "komolov_confusion_matrix FAILED RF"

assert np.array_equal(
    komolov_confusion_matrix(y, lr),
    confusion_matrix(y, lr)
), "komolov_confusion_matrix FAILED LR"

assert komolov_accuracy_score(y, rf) == accuracy_score(y, rf)
assert komolov_accuracy_score(y, lr) == accuracy_score(y, lr)

assert komolov_recall_score(y, rf) == recall_score(y, rf)
assert komolov_recall_score(y, lr) == recall_score(y, lr)

assert komolov_precision_score(y, rf) == precision_score(y, rf)
assert komolov_precision_score(y, lr) == precision_score(y, lr)

print("All tests passed successfully!")



print("\n=== RANDOM FOREST RESULTS ===")
print("Confusion matrix (RF):")
print(komolov_confusion_matrix(y, rf))
print("Accuracy:", komolov_accuracy_score(y, rf))
print("Recall:", komolov_recall_score(y, rf))
print("Precision:", komolov_precision_score(y, rf))
print("F1:", komolov_f1_score(y, rf))

print("\n=== LOGISTIC REGRESSION RESULTS ===")
print("Confusion matrix (LR):")
print(komolov_confusion_matrix(y, lr))
print("Accuracy:", komolov_accuracy_score(y, lr))
print("Recall:", komolov_recall_score(y, lr))
print("Precision:", komolov_precision_score(y, lr))
print("F1:", komolov_f1_score(y, lr))



print("\n=== SUMMARY ===")

acc_RF = komolov_accuracy_score(y, rf)
acc_LR = komolov_accuracy_score(y, lr)

rec_RF = komolov_recall_score(y, rf)
rec_LR = komolov_recall_score(y, lr)

prec_RF = komolov_precision_score(y, rf)
prec_LR = komolov_precision_score(y, lr)

f1_RF = komolov_f1_score(y, rf)
f1_LR = komolov_f1_score(y, lr)

print(f"Accuracy: RF={acc_RF:.3f}, LR={acc_LR:.3f}")
print(f"Recall:   RF={rec_RF:.3f}, LR={rec_LR:.3f}")
print(f"Precision:RF={prec_RF:.3f}, LR={prec_LR:.3f}")
print(f"F1 score: RF={f1_RF:.3f}, LR={f1_LR:.3f}")

print("\nВИСНОВОК:")
if f1_RF > f1_LR:
    print("★ Модель Random Forest показує кращу якість класифікації.")
else:
    print("★ Модель Logistic Regression працює краще за F1.")