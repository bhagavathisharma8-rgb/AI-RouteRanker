import pandas as pd

DATA_PATH = "data"

print("Loading RouteRanker AI data...")

# Real route geometry
geometry = pd.read_csv(
    f"{DATA_PATH}/route_geometry.csv"
)

# Route profile / clustering
route_profile = pd.read_csv(
    f"{DATA_PATH}/route_profile_clustered.csv"
)

# Classification inference
classification = pd.read_csv(
    f"{DATA_PATH}/route_classification_inference.csv"
)

# Optimization candidates
optimization = pd.read_csv(
    f"{DATA_PATH}/final_route_optimization_recommendations.csv"
)

print("\n==============================")
print("FILE SHAPES")
print("==============================")

print("Geometry:", geometry.shape)
print("Route profile:", route_profile.shape)
print("Classification:", classification.shape)
print("Optimization:", optimization.shape)


print("\n==============================")
print("CLASSIFICATION COLUMNS")
print("==============================")

print(
    classification.columns.tolist()
)


print("\n==============================")
print("ROUTE PROFILE COLUMNS")
print("==============================")

print(
    route_profile.columns.tolist()
)


print("\n==============================")
print("OPTIMIZATION COLUMNS")
print("==============================")

print(
    optimization.columns.tolist()
)


print("\n==============================")
print("SAMPLE CLASSIFICATION")
print("==============================")

print(
    classification.head(5).to_string(
        index=False
    )
)