import pandas as pd

def load_data(data_path):
    """Loads all necessary CSV files from the given path."""
    orders = pd.read_csv(f"{data_path}/orders.csv", low_memory=False)
    vendors = pd.read_csv(f"{data_path}/vendors.csv")
    train_customers = pd.read_csv(f"{data_path}/train_customers.csv")
    train_locations = pd.read_csv(f"{data_path}/train_locations.csv")
    test_customers = pd.read_csv(f"{data_path}/test_customers.csv")
    test_locations = pd.read_csv(f"{data_path}/test_locations.csv")
    sample_submission = pd.read_csv(f"{data_path}/SampleSubmission.csv")
    return orders, vendors, train_customers, train_locations, test_customers, test_locations, sample_submission
