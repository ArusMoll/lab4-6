import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("data_multivar_nb.txt", header=None, sep=",")
df.columns = ["x1", "x2", "label"]

X = df[["x1", "x2"]].values   # 2 ознаки
y = df["label"].values        # класи


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


model_nb = GaussianNB()
model_nb.fit(X_train, y_train)

pred_nb = model_nb.predict(X_test)

acc_nb = accuracy_score(y_test, pred_nb)
print("Naive Bayes accuracy:", acc_nb)
print("\nNaive Bayes classification report:")
print(classification_report(y_test, pred_nb))
print("Naive Bayes confusion matrix:")
print(confusion_matrix(y_test, pred_nb))

model_svm = SVC(kernel="rbf", gamma="scale")
model_svm.fit(X_train, y_train)

pred_svm = model_svm.predict(X_test)

acc_svm = accuracy_score(y_test, pred_svm)
print("\nSVM accuracy:", acc_svm)
print("\nSVM classification report:")
print(classification_report(y_test, pred_svm))
print("SVM confusion matrix:")
print(confusion_matrix(y_test, pred_svm))

