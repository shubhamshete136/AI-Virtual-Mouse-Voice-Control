"""Train an SVM classifier on provided CSV landmark dataset(s).
Usage:
  python train_model.py --data_dir dataset --model_out model/gesture_svm.joblib
"""
import argparse
import os
import joblib
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from utils import load_csvs_from_dir, ensure_dir

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--model_out', default='model/gesture_svm.joblib')
    args = parser.parse_args()

    print('Loading data from', args.data_dir)
    X, y = load_csvs_from_dir(args.data_dir)
    print('X shape:', X.shape, 'y shape:', y.shape)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print('Train size:', X_train.shape[0], 'Test size:', X_test.shape[0])

    clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True))
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print('\n=== Classification report ===')
    print(classification_report(y_test, preds))

    ensure_dir(os.path.dirname(args.model_out) or '.')
    joblib.dump(clf, args.model_out)
    print('Saved model to', args.model_out)

if __name__ == '__main__':
    main()
