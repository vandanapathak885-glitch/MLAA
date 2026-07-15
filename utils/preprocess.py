import pandas as pd

def preprocess_data(filepath):
    df = pd.read_csv(filepath)
    location_map = {'Intersection A': 0, 'Intersection B': 1, 'Intersection C': 2}
    df['Location'] = df['Location'].map(location_map)
    df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
    df['Hour'] = df['Time'].dt.hour
    df.dropna(inplace=True)
    return df
