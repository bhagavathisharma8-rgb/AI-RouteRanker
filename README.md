**# AI-RouteRanker**



**## AI-Powered Public Transit Route Optimization**



**AI-RouteRanker is an AI-powered transit intelligence dashboard developed as part of the \*\*Infosys Springboard Internship – 7.0 Batch-04\*\*.**



**The project analyzes GTFS-based public transit data to understand scheduled service patterns, identify route clusters, classify service intensity, analyze route connectivity, and generate route optimization recommendations for planning review.**



**## Project Objectives**



**- Analyze GTFS public transit data.**

**- Understand route-level scheduled service patterns.**

**- Identify similar route groups using machine learning.**

**- Detect route clusters and unusual route patterns.**

**- Classify scheduled service intensity.**

**- Analyze route and stop connectivity.**

**- Identify overlapping routes for optimization review.**

**- Present results through an interactive Streamlit dashboard.**



**## Dataset**



**The project uses General Transit Feed Specification (GTFS) data containing:**



**- Routes**

**- Trips**

**- Stops**

**- Stop times**



**The current implementation analyzes the Delhi public transit network.**



**### Dataset Size**



**- 2,403 routes**

**- 89,393 trips**

**- 10,559 stops**

**- 3.7+ million stop-time records**



**## Machine Learning**



**### K-Means Clustering**



**K-Means was used to group routes according to scheduled service characteristics.**



**- Number of clusters: 2**

**- Silhouette Score: 0.4591**



**### DBSCAN**



**DBSCAN was used to identify dense route groups and unusual route patterns.**



**- Clusters identified: 3**

**- Noise points: 52**

**- Silhouette Score: 0.4307**



**### PCA**



**Principal Component Analysis was used for dimensionality reduction and visualization.**



**- First two components explain approximately 69.30% of variance.**



**### Classification**



**Two classification models were evaluated:**



**| Model | Accuracy |**

**|---|---:|**

**| Random Forest | 97.92% |**

**| XGBoost | 97.09% |**



**Random Forest was selected as the primary classification model.**



**## Route Optimization**



**RouteRanker identifies route pairs with significant scheduled overlap and shared stops.**



**The optimization module provides:**



**- Optimization candidates**

**- High-priority review candidates**

**- Route overlap information**

**- Shared stop information**

**- Similarity scores**



**These are \*\*planning-review recommendations\*\*, not automatic route merger decisions.**



**## Route Connectivity**



**The dashboard can visualize:**



**- Selected route**

**- Connected GTFS routes**

**- Shared stops**

**- Route stop locations**



**Connectivity is derived from GTFS scheduled service data.**



**## Streamlit Dashboard**



**The application provides interactive pages for:**



**- Overview**

**- Route Map**

**- Route Analysis**

**- Route Classification**

**- Optimization Recommendations**

**- Model Performance**



**## Technology Stack**



**- Python**

**- Pandas**

**- NumPy**

**- Scikit-learn**

**- XGBoost**

**- Streamlit**

**- Folium**

**- Streamlit-Folium**

**- Matplotlib**

**- Pillow**

**- GTFS**



**## Project Structure**



**```text**

**AI-RouteRanker/**

**│**

**├── app.py**

**├── requirements.txt**

**├── README.md**

**│**

**├── assets/**

**│**

**├── data/**

**│   ├── routes.txt**

**│   ├── stops.txt**

**│   ├── trips.txt**

**│   ├── route\_geometry.csv**

**│   ├── route\_stop\_index.csv**

**│   ├── stop\_connectivity.csv**

**│   ├── route\_profile\_clustered.csv**

**│   ├── route\_profile\_dbscan.csv**

**│   └── route\_classification\_inference.csv**

**│**

**├── images/**

**│**

**├── build\_ai\_map\_data.py**

**├── build\_route\_geometry.py**

**├── test\_ai\_map\_data.py**

**└── test\_real\_routes.py**

