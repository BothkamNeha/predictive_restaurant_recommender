from src.data_loader import load_data
from src.recommender import build_baseline_model, create_submission
from src.utils import pseudo_distance

DATA_PATH = "data"
OUTPUT_PATH = "submission/submission_baseline.csv"

if __name__ == "__main__":
    # Load
    orders, vendors, train_customers, train_locations, test_customers, test_locations, sample_submission = load_data(DATA_PATH)

    # Build baseline model
    top_vendor_by_cust_loc, global_popularity = build_baseline_model(orders, vendors)

    # Predict for test set (match sample_submission length)
    predictions = []
    for i in range(len(sample_submission)):
        row = test_locations.iloc[i]
        cid = row["customer_id"]
        locn = row["location_number"]

        vend = top_vendor_by_cust_loc.get((cid, locn))

        if vend is None:
            distances = pseudo_distance(
                row["latitude"], row["longitude"],
                vendors["latitude"].values, vendors["longitude"].values
            )
            nearest_idx = distances.argmin()
            vend = int(vendors.iloc[nearest_idx]["id"])

        if vend is None and not global_popularity.empty:
            vend = int(global_popularity.iloc[0]["vendor_id"])

        predictions.append(vend)

    # Create submission
    submission = create_submission(test_locations, sample_submission, predictions)
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Submission file saved to {OUTPUT_PATH}")