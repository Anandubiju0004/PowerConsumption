import pandas as pd

def load_and_clean_data(filepath):
    """
    Load the dataset, convert datetime, clean NaNs, and set Datetime as index.
    """
    df = pd.read_csv(filepath)
    df['Datetime'] = pd.to_datetime(df['Datetime'], dayfirst=True, errors='coerce')
    df.dropna(subset=['Datetime'], inplace=True)
    df.set_index('Datetime', inplace=True)
    return df


if __name__ == "__main__":
    # ✅ Use a raw string (r"") to avoid unicodeescape errors
    filepath = r"C:\Users\Anandubiju\OneDrive\Desktop\ml_power_project\PowerConsumption\data\powerconsumption.csv"
    
    df = load_and_clean_data(filepath)
    print("✅ Data loaded successfully!")
    print("Shape:", df.shape)
    print(df.head())

