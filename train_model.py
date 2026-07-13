from sklearn.datasets import fetch_openml
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import pandas
import joblib

print("Fetching MNIST dataset...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist['data'], mnist['target']


print("Training RBF Kernel SVM...")
rbf_model = SVC(kernel='rbf')
rbf_model.fit(X, y)

print("Saving model to svm_rbf_model.joblib...")
joblib.dump(rbf_model, 'svm_rbf_model.joblib')
print("Model trained and saved successfully!")