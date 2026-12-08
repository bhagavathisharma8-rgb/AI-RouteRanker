# AI-RouteRanker

## AI-Powered Public Transit Route Optimization

RouteRanker is an AI-powered transit intelligence system designed to analyze scheduled public transit data, identify route service patterns, detect route similarities, and generate route optimization recommendations for planning review.

The project uses GTFS (General Transit Feed Specification) data from Delhi and applies data preprocessing, exploratory analysis, clustering, classification, and route-pair optimization techniques.

> **Important:** The current system uses GTFS scheduled service data. It does not contain passenger ridership or actual demand data. Therefore, recommendations represent planning-review opportunities based on scheduled service patterns, route overlap, and stop activity.

## Project Objectives

- Analyze public transit routes using GTFS data.
- Understand scheduled service intensity and route activity.
- Identify similar route groups using machine learning.
- Classify routes according to scheduled service intensity.
- Detect route overlap and connectivity.
- Generate route-pair optimization recommendations.
- Provide an interactive Streamlit dashboard for transit analysis.

## Dataset

The project uses GTFS data for Delhi public transit.

Main dataset components:

- `routes.txt`
- `trips.txt`
- `stops.txt`
- `stop_times.txt`

The processed project includes precomputed datasets so the dashboard can operate without requiring the large raw `stop_times.txt` file.

### Dataset Statistics

| Metric | Value |
|---|---:|
| Routes | 2,403 |
| Trips | 89,393 |
| Stops | 10,559 |
| Stop-time records | 3,724,320 |

## Machine Learning Approach

### 1. K-Means Clustering

K-Means clustering was used to group routes according to their scheduled service characteristics.

- Number of clusters: 2
- Silhouette score: 0.4591
- Cluster 1: 2,088 routes
- Cluster 2: 315 routes

### 2. DBSCAN Clustering

DBSCAN was used to identify route groups and potential outlier routes.

- Clusters identified: 3
- Noise routes: 52
- Silhouette score: 0.4307

### 3. PCA

Principal Component Analysis was used for dimensionality reduction and visualization.

The first two principal components explain approximately 69.30% of the variance.

### 4. Route Classification

Machine learning classification models were evaluated for predicting scheduled service intensity.

| Model | Accuracy |
|---|---:|
| Random Forest | 97.92% |
| XGBoost | 97.09% |

Random Forest achieved the highest classification accuracy.

## Route Optimization

RouteRanker evaluates route pairs using factors such as:

- Route overlap
- Shared stops
- Scheduled service activity
- Route characteristics
- Similarity between route patterns

The final optimization dataset contains:

- 56 optimization candidates
- 15 high-priority reviews

These recommendations are intended for **human planning review** and are not automatic route-merger decisions.

## Dashboard

The Streamlit dashboard provides:

- Network overview
- Route analysis
- Route classification
- Optimization recommendations
- Model performance
- Interactive route map
- GTFS route and stop visualization

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Folium
- Streamlit-Folium
- Matplotlib
- Pillow
- GTFS
- Machine Learning

## Project Structure

```text
AI-RouteRanker/
│
├── app.py
├── ai_map_app.py
├── ai_map_live_demo.py
├── map_app.py
│
├── build_ai_map_data.py
├── build_route_geometry.py
├── test_ai_map_data.py
├── test_real_routes.py
├── map_test.py
│
├── data/
│   ├── routes.txt
│   ├── stops.txt
│   ├── trips.txt
│   ├── route_geometry.csv
│   ├── route_profile_clustered.csv
│   ├── route_profile_dbscan.csv
│   ├── route_classification_inference.csv
│   ├── route_stop_index.csv
│   ├── stop_connectivity.csv
│   ├── final_route_optimization_recommendations.csv
│   ├── enriched_route_optimization_recommendations.csv
│   └── ai_route_map_data.csv
│
├── images/
│   ├── kmeans_cluster_visualization.png
│   ├── dbscan_cluster_visualization.png
│   ├── classification_model_comparison.png
│   ├── random_forest_feature_importance.png
│   └── top15_route_optimization_candidates.png
│
└── assets/
    ├── hero_bus.png
    ├── map_feature.png
    ├── route_feature.png
    └── street image.png
```

## Key Results

RouteRanker demonstrates how scheduled GTFS transit data can be combined with machine learning and optimization techniques to support transit network analysis.

Key findings include:

- 2,403 routes analyzed.
- 10,559 transit stops analyzed.
- 2-cluster K-Means segmentation.
- DBSCAN identified 52 noise routes.
- Random Forest achieved 97.92% classification accuracy.
- 56 route-pair optimization candidates identified.
- 15 candidates classified as high-priority for planning review.

## Limitations

The current project has several limitations:

- Passenger ridership data is not included.
- Actual passenger demand cannot be inferred from GTFS schedules alone.
- Real-time vehicle positions are not included.
- Optimization recommendations require human validation.
- Results are based on scheduled transit service patterns.

## Future Scope

Future improvements could include:

- GTFS-Realtime vehicle positions.
- Passenger ridership and demand data.
- Real-time route monitoring.
- Travel-time and congestion data.
- Advanced route optimization algorithms.
- Integration with live transit APIs.
- Multi-city transit analysis.
- Deployment as a production-scale transit planning platform.

## Author

**Bhagavathi Sharma**

MCA — Computer Applications

## License

This project is licensed under the MIT License.
