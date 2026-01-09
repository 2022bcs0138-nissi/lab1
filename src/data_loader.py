import pandas as pd

def load_data(path):
    df = pd.read_csv(path, sep=';')
    return df

if __name__ == "__main__":
    df = load_data("data/winequality-red.csv")
    print("Samples:", df.shape[0])
    print("Features:", df.shape[1] - 1)
    print("Target:", "quality")
    print(df.isnull().sum())
