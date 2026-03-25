
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import math
import itertools
import warnings
warnings.filterwarnings("ignore")

# sklearn & nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression

import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

# -----------------------------
# 1) SYNTHETIC DATA GENERATION
# -----------------------------
# Create a synthetic Points of Interest (POI) dataset
poi_list = [
    ("Taj Mahal", "Historical", "A symbol of love built by Shah Jahan."),
    ("Red Fort", "Historical", "An old fort complex from Mughal times."),
    ("India Gate", "Monument", "War memorial and popular tourist attraction."),
    ("Humayun Tomb", "Historical", "A beautiful Mughal tomb with gardens."),
    ("Qutub Minar", "Monument", "A tall minaret with historic carvings."),
    ("Lotus Temple", "Temple", "Modern lotus-shaped temple open to all."),
    ("Gateway of India", "Monument", "Arch-monument by the sea."),
    ("Marine Drive", "Beach", "Coastal promenade with evening views."),
    ("Charminar", "Historical", "Historic mosque and landmark."),
    ("Jaipur Palace", "Historical", "Royal palace with rich art and architecture."),
    ("Hawa Mahal", "Historical", "The pink sandstone palace with windows."),
    ("Mysore Palace", "Historical", "Royal residency & festival venue."),
    ("Ooty Lake", "Nature", "Scenic lake in hill station."),
    ("Golden Temple", "Temple", "Sikh gurdwara with holy pond."),
    ("Ganges Ghats", "Religious", "Sacred riverfront steps and rituals.")
]

# Build dataframe
poi_df = pd.DataFrame(poi_list, columns=["Place", "Category", "Description"])

# Add simulated coordinates (rough India bounding box)
np.random.seed(42)
poi_df["Latitude"] = np.random.uniform(8.0, 30.0, len(poi_df))
poi_df["Longitude"] = np.random.uniform(68.0, 88.0, len(poi_df))
poi_df["Rating"] = np.round(np.random.uniform(3.5, 5.0, len(poi_df)), 2)
poi_df["AvgDailyVisitors"] = np.random.randint(200, 5000, len(poi_df))  # synthetic popularity

print("POI sample:")
print(poi_df.head())

# Create synthetic users and their ratings (sparse)
users = [f"user_{i}" for i in range(1, 31)]  # 30 users
ratings = []
for u in users:
    # each user rates 5-10 random places
    places_sample = poi_df.sample(random.randint(4, 8)).reset_index()
    for idx, row in places_sample.iterrows():
        rating = max(1.0, min(5.0, np.random.normal(loc=row["Rating"], scale=0.7)))
        ratings.append({"User": u, "Place": row["Place"], "Rating": round(rating, 1)})

ratings_df = pd.DataFrame(ratings)
print("\nSample ratings:")
print(ratings_df.head())

# -----------------------------
# 2) CONTENT-BASED RECOMMENDER (TF-IDF)
# -----------------------------
stop_words = set(stopwords.words('english'))

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(poi_df["Description"])
content_sim = cosine_similarity(tfidf_matrix)

# function: given a place name return top N similar places
def content_similar_places(place_name, top_n=5):
    if place_name not in poi_df["Place"].values:
        return pd.DataFrame()
    idx = poi_df[poi_df["Place"] == place_name].index[0]
    scores = list(enumerate(content_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top_idxs = [i for i, score in scores[1: top_n+1]]
    return poi_df.iloc[top_idxs][["Place", "Category", "Description", "Rating"]]

# -----------------------------
# 3) SIMPLE COLLABORATIVE FILTERING (USER-BASED)
# -----------------------------
# Build user-item matrix
user_item = ratings_df.pivot_table(index="User", columns="Place", values="Rating").fillna(0)

# Use NearestNeighbors on users
nbrs = NearestNeighbors(metric='cosine', algorithm='brute')
nbrs.fit(user_item.values)

def recommend_collaborative(target_user, n_recommend=5):
    if target_user not in user_item.index:
        return pd.DataFrame()
    user_idx = list(user_item.index).index(target_user)
    distances, indices = nbrs.kneighbors([user_item.values[user_idx]], n_neighbors=4)
    similar_users_idx = indices.flatten()[1:]  # skip the user itself
    similar_users = [user_item.index[i] for i in similar_users_idx]
    # aggregate ratings from similar users
    agg = user_item.loc[similar_users].replace(0, np.nan).mean(axis=0).dropna()
    # remove items already rated by target_user
    already = user_item.loc[target_user]
    not_rated = agg[already == 0]
    if not_rated.empty:
        # fallback: top rated places
        return poi_df.sort_values("Rating", ascending=False).head(n_recommend)[["Place", "Category", "Rating"]]
    top_places = not_rated.sort_values(ascending=False).head(n_recommend).index.tolist()
    return poi_df[poi_df["Place"].isin(top_places)][["Place", "Category", "Rating"]]

# -----------------------------
# 4) HYBRID RECOMMENDER
# -----------------------------
def hybrid_recommend(user_id=None, interest=None, top_n=6):
    # content suggestions by category/interest
    content_part = poi_df[poi_df["Category"] == interest].sort_values("Rating", ascending=False).head(max(2, top_n//3))
    # collaborative suggestions
    collab_part = recommend_collaborative(user_id, n_recommend=max(2, top_n//3))
    # similarity-based suggestions for top rated place in content_part
    extra = pd.DataFrame()
    if not content_part.empty:
        base_place = content_part.iloc[0]["Place"]
        extra = content_similar_places(base_place, top_n=2)
    # combine and drop duplicates
    combined = pd.concat([content_part, collab_part, extra]).drop_duplicates(subset="Place").head(top_n)
    if combined.empty:
        # fallback to top-rated
        combined = poi_df.sort_values("Rating", ascending=False).head(top_n)
    return combined.reset_index(drop=True)

# -----------------------------
# 5) CLUSTER POIs (HOTSPOTS)
# -----------------------------
coords = poi_df[["Latitude", "Longitude"]].values
scaler = StandardScaler()
coords_scaled = scaler.fit_transform(coords)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
poi_df["Cluster"] = kmeans.fit_predict(coords_scaled)

# Visualize clusters
plt.figure(figsize=(7,5))
sns.scatterplot(x=poi_df["Longitude"], y=poi_df["Latitude"], hue=poi_df["Cluster"], s=120)
for i, row in poi_df.iterrows():
    plt.text(row["Longitude"]+0.15, row["Latitude"]+0.08, row["Place"], fontsize=8)
plt.title("POI Clusters (Hotspots)")
plt.xlabel("Longitude"); plt.ylabel("Latitude")
plt.show()

# -----------------------------
# 6) SIMPLE TSP ROUTE (BRUTE-FORCE for small n)
# -----------------------------
def euclidean(a, b):
    return np.linalg.norm(np.array(a)-np.array(b))

def tsp_bruteforce(points):
    # points: list of (lat, lon)
    n = len(points)
    if n <= 1:
        return list(range(n)), 0
    min_route = None
    min_dist = float('inf')
    for perm in itertools.permutations(range(n)):
        dist = 0
        for i in range(n-1):
            dist += euclidean(points[perm[i]], points[perm[i+1]])
        if dist < min_dist:
            min_dist = dist
            min_route = perm
    return list(min_route), min_dist

# -----------------------------
# 7) DEMAND / FOOTFALL PREDICTION (Linear Regression)
# -----------------------------
# Simulate historical yearly footfall for each POI (2018-2023)
years = np.arange(2018, 2024)
history = []
for i, place in poi_df.iterrows():
    base = poi_df.loc[i, "AvgDailyVisitors"]  # using this as base popularity
    # create upward trend with noise
    values = (base * (1 + 0.08 * (years - 2018))) + np.random.normal(0, base*0.05, len(years))
    values = np.maximum(20, values.astype(int))
    history.append(pd.DataFrame({
        "Place": place["Place"],  # Fixed: Use place name, not full Series
        "Year": years,
        "Visitors": values
    }))

history_df = pd.concat(history, ignore_index=True)

# Train a linear model for total tourism trend (sum across places)
agg_history = history_df.groupby("Year")["Visitors"].sum().reset_index()
lr = LinearRegression()
lr.fit(agg_history["Year"].values.reshape(-1,1), agg_history["Visitors"].values)

future_years = np.array([2024, 2025, 2026, 2027, 2028]).reshape(-1,1)
future_total = lr.predict(future_years).astype(int)

print("\nPredicted total visitors (all POIs combined):")
for y, v in zip(future_years.flatten(), future_total):
    print(f" Year {y}: ~{v} visitors")

# Plot historical + future
plt.figure(figsize=(8,4))
plt.plot(agg_history["Year"], agg_history["Visitors"], marker='o', label="Historical")
plt.plot(future_years.flatten(), future_total, marker='o', linestyle='--', label="Predicted")
plt.title("Total Visitor Trend Prediction")
plt.xlabel("Year"); plt.ylabel("Visitors")
plt.legend(); plt.grid(True)
plt.show()

# Also predict next-year visitors per place using a simple growth model (linear extrapolation)
place_predictions = []
for place in poi_df["Place"].values:
    sub = history_df[history_df["Place"] == place]
    model = LinearRegression()
    model.fit(sub["Year"].values.reshape(-1,1), sub["Visitors"].values)
    pred_next = int(model.predict(np.array([[2024]]))[0])
    place_predictions.append({"Place": place, "Pred2024Visitors": max(0, pred_next)})

place_pred_df = pd.DataFrame(place_predictions).sort_values("Pred2024Visitors", ascending=False)
print("\nTop place predictions for 2024 (by visitors):")
print(place_pred_df.head())

# Save history and predictions
history_df.to_csv("poi_history.csv", index=False)
place_pred_df.to_csv("place_predictions_2024.csv", index=False)
print("\nSaved history to 'poi_history.csv' and predictions to 'place_predictions_2024.csv'")

# -----------------------------
# 8) EXAMPLE FLOW: RUN RECOMMENDER, GENERATE ITINERARY, OPTIMIZE ROUTE
# -----------------------------
# Example: ask for recommendations for a given user and interest
example_user = "user_5"
example_interest = "Historical"  # can be changed

print(f"\nHybrid recommendations for {example_user} with interest='{example_interest}':\n")
hyb = hybrid_recommend(user_id=example_user, interest=example_interest, top_n=6)
print(hyb[["Place", "Category", "Rating"]])

# Create itinerary (select top 4 recommended places)
itinerary_places = hyb.head(4)["Place"].tolist()
itinerary_df = poi_df[poi_df["Place"].isin(itinerary_places)][["Place", "Category", "Latitude", "Longitude", "Rating"]].reset_index(drop=True)
print("\nProposed Itinerary (raw):")
print(itinerary_df)

# Optimize route for this itinerary
points = itinerary_df[["Latitude", "Longitude"]].values.tolist()
route_idx, route_dist = tsp_bruteforce(points)
ordered_itinerary = itinerary_df.iloc[list(route_idx)].reset_index(drop=True)
ordered_itinerary["VisitOrder"] = ordered_itinerary.index + 1
print("\nOptimized Itinerary with Visit Order:")
print(ordered_itinerary[["VisitOrder", "Place", "Category", "Rating"]])
print(f"\nEstimated route distance (euclidean approx): {route_dist:.2f}")

# Visualize itinerary route
plt.figure(figsize=(7,5))
plt.scatter(poi_df["Longitude"], poi_df["Latitude"], label="All POIs", alpha=0.4)
plt.scatter(ordered_itinerary["Longitude"], ordered_itinerary["Latitude"], color='red', label="Itinerary")
# Draw lines connecting ordered route
lon = ordered_itinerary["Longitude"].values
lat = ordered_itinerary["Latitude"].values
plt.plot(lon, lat, '-o', color='red')
for i, row in ordered_itinerary.iterrows():
    plt.text(row["Longitude"]+0.1, row["Latitude"]+0.05, f"{row['VisitOrder']}-{row['Place']}", fontsize=8)
plt.title("Optimized Itinerary Route (approx)")
plt.xlabel("Longitude"); plt.ylabel("Latitude"); plt.legend()
plt.show()

# Save outputs
hyb.to_csv("hybrid_recommendations.csv", index=False)
ordered_itinerary.to_csv("final_itinerary.csv", index=False)
print("\nSaved 'hybrid_recommendations.csv' and 'final_itinerary.csv'")

# -----------------------------
# 9) SIMPLE USER INTERFACE (TEXT-BASED)
# -----------------------------
def text_interface():
    print("\n--- Simple Text Interface ---")
    uid = input("Enter your user id (e.g., user_1): ").strip()
    interest = input("Enter interest (Historical/Monument/Temple/Beach/Nature/Religious): ").strip()
    if uid == "":
        uid = random.choice(users)
        print("No user provided. Using random user:", uid)
    if interest not in list(poi_df["Category"].unique()):
        print("Interest not recognized. Picking 'Historical' by default.")
        interest = "Historical"

    recs = hybrid_recommend(user_id=uid, interest=interest, top_n=6)
    print(f"\nTop recommendations for {uid} (Interest: {interest}):")
    print(recs[["Place", "Category", "Rating"]])

    choice = input("\nGenerate itinerary and optimize route from these? (y/n): ").strip().lower()
    if choice == 'y':
        selected = recs.head(4)
        points = selected.merge(poi_df, on="Place")[["Latitude", "Longitude"]].values.tolist()
        route_idx, _ = tsp_bruteforce(points)
        ordered = selected.iloc[list(route_idx)].reset_index(drop=True)
        print("\nOptimized itinerary:")
        for i, r in ordered.iterrows():
            print(f" {i+1}. {r['Place']} ({r['Category']}) - Rating: {r['Rating']}")
        print("\nItinerary saved to 'final_itinerary.csv'")
        ordered.merge(poi_df, on="Place")[["Place", "Category", "Latitude", "Longitude", "Rating"]].to_csv("final_itinerary.csv", index=False)
    else:
        print("Okay. Exiting text UI.")

# Uncomment the line below to use text interface in interactive run (Colab input prompts may not work in some modes)
# text_interface()

# -----------------------------
# PROJECT COMPLETE
# -----------------------------
print("\nProject run complete. Files generated:")
print(" - poi_history.csv")
print(" - place_predictions_2024.csv")
print(" - hybrid_recommendations.csv")
print(" - final_itinerary.csv")
print("\nYou can now use these outputs in your project report and PPT.")