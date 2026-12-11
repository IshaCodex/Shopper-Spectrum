# 🛒 Shopper Spectrum: Customer Segmentation & Product Recommendations

An end-to-end e-commerce analytics and machine learning web application built with **Python**, **Scikit-Learn**, and **Streamlit**. This project segments online retail customers using **RFM (Recency, Frequency, Monetary)** K-Means clustering and delivers real-time product recommendations via **Item-Based Collaborative Filtering**.

---

## 📌 Problem Statement & Business Use Cases
E-commerce platforms generate massive volumes of transaction data daily. Analyzing purchase behavior enables businesses to:
- **Target Marketing Campaigns:** Tailor promotions to high-value, regular, occasional, and at-risk shoppers.
- **Personalize Product Discovery:** Recommend complementary products based on historical co-purchase patterns.
- **Prevent Customer Churn:** Identify dormant shoppers early for retention and win-back campaigns.
- **Optimize Inventory & Pricing:** Align stock allocation with high-demand products and customer buying cycles.

---

## 📊 Dataset & Preprocessing Summary
- **Source:** Online Retail Transaction Dataset (`2022-12-01` to `2023-12-09`)
- **Raw Records:** 541,909 transactions across 8 attributes (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`)
- **Data Cleaning Pipeline:**
  - Removed 135,080 records with missing `CustomerID` and 1,454 records with missing `Description`
  - Excluded cancelled invoices (`InvoiceNo` starting with `'C'`)
  - Filtered out non-positive `Quantity` and `UnitPrice` entries (`<= 0`)
  - Removed 5,192 exact duplicate rows
- **Cleaned Dataset:** **392,692 valid transactions** | **4,338 unique customers** | **3,866 unique products** | **$8,887,208.89 total revenue**

---

## 🧠 Methodology & Model Results

### 1. Customer Segmentation (RFM + K-Means Clustering)
- **Feature Engineering:** Computed **Recency** (days since last purchase), **Frequency** (unique invoice count), and **Monetary** (total spend) per customer.
- **Preprocessing & Model:** Applied `np.log1p()` transformation followed by `StandardScaler`, then trained K-Means ($k = 4$, Silhouette Score = `0.3375`).

| Cluster ID | Segment Label | Customer Count | Avg Recency (Days) | Avg Frequency | Avg Monetary ($) | Behavioral Profile |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **0** | **High-Value** | 713 | 12.17 | 13.75 | $8,088.02 | Recent, frequent, highest-spending VIP shoppers |
| **3** | **Regular** | 1,166 | 71.64 | 4.08 | $1,801.78 | Steady repeat buyers with solid basket value |
| **2** | **Occasional** | 837 | 17.70 | 2.19 | $557.32 | Recent/newer buyers with low order frequency |
| **1** | **At-Risk** | 1,622 | 181.51 | 1.32 | $341.00 | Dormant shoppers (6+ months since last order) |

### 2. Product Recommendation System (Item-Based Collaborative Filtering)
- Constructed a `4,338 × 3,866` Customer–Product purchase quantity matrix.
- Computed **Cosine Similarity** across product vectors to retrieve the top 5 most similar items for any selected product.

---

## 🖥️ Streamlit Web Application Features
1. **Customer Segmentation Module:** Input a customer's `Recency`, `Frequency`, and `Monetary` values to predict their cluster ID and behavioral segment in real time.
2. **Product Recommender Module:** Select a product from the catalog to generate the top 5 similar product recommendations.

---

## 📁 Project Structure
```text
Shopper_Spectrum/
├── models/
│   ├── kmeans_model.pkl        # Trained K-Means clustering model (k=4)
│   ├── scaler.pkl              # Fitted StandardScaler for log-transformed RFM inputs
│   ├── cluster_map.pkl         # Cluster ID to segment label mapping
│   └── top_recs.pkl            # Precomputed top-5 cosine similarity recommendations
├── notebooks/
│   └── shopper_spectrum.ipynb  # Data cleaning, EDA, RFM clustering & collaborative filtering
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── .gitignore                  # Excludes venv, cache, and raw CSV dataset
└── README.md                   # Project documentation

## 🎥 App Demo
[Watch Streamlit App Demo Video](https://drive.google.com/file/d/1avQy76NxQ2PfNUgXU4jfZGrv4mw7oO2i/view?usp=sharing)
