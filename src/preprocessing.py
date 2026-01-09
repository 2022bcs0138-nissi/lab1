from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def split_data(X, y, test_size=0.2, scale=False):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test
