import pandas as pd
from .utils import pseudo_distance

def build_baseline_model(orders, vendors):
    """Returns:
    - top_vendor_by_cust_loc: dict mapping (customer_id, location_number) -> vendor_id
    - global_popularity: DataFrame of vendors sorted by total orders
    """
    # Top vendor for each (customer, location)
    cust_loc_counts = (
        orders.groupby(["customer_id", "LOCATION_NUMBER", "vendor_id"])
        .size()
        .reset_index(name="order_count")
    )
    cust_loc_counts = cust_loc_counts.sort_values(
        ["customer_id", "LOCATION_NUMBER", "order_count"], ascending=[True, True, False]
    )
    top_vendor_by_cust_loc = {
        (row["customer_id"], row["LOCATION_NUMBER"]): int(row["vendor_id"])
        for _, row in cust_loc_counts.groupby(["customer_id", "LOCATION_NUMBER"]).first().reset_index().iterrows()
    }

    # Global popularity
    global_popularity = (
        orders.groupby("vendor_id")
        .size()
        .reset_index(name="global_orders")
        .sort_values("global_orders", ascending=False)
    )

    return top_vendor_by_cust_loc, global_popularity

# ...existing code...
def recommend_for_test(test_locations, vendors, top_vendor_by_cust_loc, global_popularity):
    preds = []
    for _, row in test_locations.iterrows():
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

        preds.append(vend)
    return preds
# ...existing code...

def create_submission(test_locations, sample_submission, predictions):
    """Creates a submission DataFrame in the required format."""
    submission = sample_submission.copy()
    submission["target"] = predictions
    return submission
