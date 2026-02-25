# Olist E-Commerce — End-to-End Machine Learning Project

> **Classification · Regression · Clustering · NLP · Time-Series**

---

## Overview

Olist is a Brazilian e-commerce marketplace connecting small businesses to customers across Brazil. This project applies five ML techniques to address core operational challenges — late deliveries, poor reviews, unpredictable freight costs, and poor inventory planning.

The Problem: Olist, a Brazilian e-commerce marketplace, was facing late deliveries, poor customer reviews, high freight costs, inconsistent seller performance, and no visibility into future demand.

The Goal: Use Olist's own transactional data to build predictive models that turn historical records into actionable business intelligence.

What Was Built:

Late Delivery Predictor (Classification) — Flags orders likely to arrive late using geo-distance, product weight, and regional delay patterns.

Freight & Order Value Estimator (Regression) — Identifies orders where shipping costs are disproportionately high relative to product price.

Customer Segmentation (Clustering) — Groups customers by buying behavior combined with their regional delivery risk profile.

Review Dissatisfaction Analyzer (NLP) — Classifies 1-star reviews by root cause: delivery failure, product quality, or seller behavior.

Demand Forecaster (Time-Series) — Predicts future demand by product category so sellers can plan inventory ahead of seasonal spikes.


The Business Value: Moves Olist from reactive problem-solving to proactive decision-making — reducing delays, protecting margins, improving customer satisfaction, and empowering sellers with forward-looking insights.


---

## Dataset

**Source:** [Olist E-Commerce Public Dataset — Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The dataset covers ~100k orders placed on the Olist marketplace between 2016 and 2018. It spans the full order lifecycle — from purchase to delivery and customer review — across 9 relational tables.

| Table | Description |
|---|---|
| `olist_orders_dataset` | Order status, timestamps (purchase, approval, delivery) |
| `olist_order_items_dataset` | Per-item price, freight, seller, shipping deadline |
| `olist_products_dataset` | Product dimensions, weight, category |
| `olist_customers_dataset` | Customer location (city, state, zip) |
| `olist_sellers_dataset` | Seller location |
| `olist_geolocation_dataset` | Zip code → lat/lng mapping |
| `olist_order_payments_dataset` | Payment type, installments, value |
| `olist_order_reviews_dataset` | Star rating, review title and comment text |
| `olist_product_category_name_translation` | Portuguese → English category names |
| Refer Charts at | `ML-NLP Ecommerce Project/data_files/main_charts` |
| Refer the document Summary at | ML-NLP Ecommerce Project/data_files/MLProject_concise_summary.odt |
---

## Table of Contents

1. [Late Delivery Prediction — Classification](#1-late-delivery-prediction--classification)
2. [Freight Cost & Order Value Estimation — Regression](#2-freight-cost--order-value-estimation--regression)
3. [Customer Segmentation — Clustering](#3-customer-segmentation--clustering)
4. [Review Dissatisfaction Analysis — NLP](#4-review-dissatisfaction-analysis--nlp)
5. [Demand Forecasting — Time-Series](#5-demand-forecasting--time-series)

---

## 1. Late Delivery Prediction — Classification

**Tables used:** `orders`, `order_items`, `products`, `customers`, `sellers`, `geolocation`

**Features:** `distance_km`, `same_state`, `is_remote_state`, `approval_time_hrs`, `carrier_pickup_time_hrs`, `shipping_window_days`, `freight_to_price_ratio`, `purchase_month/day/hour`

**Encoding:** Label Encoding for `customer_state`, `seller_state`, `product_category_name` (73 values). MinMaxScaler for Logistic Regression only.

| Model | Accuracy | F1 (Late) | ROC-AUC | Specifics | Chosen? |
|---|---|---|---|---|---|
| Logistic Regression | 69% | 0.27 | 0.76 | MinMaxScaler; `class_weight=balanced`; `max_iter=2000` | — |
| Random Forest (Base) | 93% | 0.20 | 0.83 | 100 trees; `class_weight=balanced`; default threshold | — |
| Random Forest (Tuned) | 90% | 0.43 | 0.83 | Threshold lowered via Precision-Recall curve to maximise F1 | Yes|

Tuned RF catches 47% of late orders vs 12% base. LR precision too low (16%) — too many false alarms for operational use.

> **Insight:** Geo-distance and carrier pickup time are the top delay drivers. Cross-state orders — especially to remote states — need proactive delivery adjustments at order confirmation.

---

## 2. Freight Cost & Order Value Estimation — Regression

**Tables used:** `order_items`, `products`, `customers`, `sellers`, `orderPayment`

**Features (Freight):** `price`, `product_weight_g`, `product_volume_cm3` (L×H×W)
**Features (Order Value):** `total_items`, `total_price`, `total_freight` (order-level aggregates)

| Model | MAE (BRL) | RMSE (BRL) | R² | Specifics | Chosen? |
|---|---|---|---|---|---|
| Decision Tree | 6.54 | 11.82 | 0.47 | Baseline; default params | — |
| Random Forest (Base) | 6.09 | 11.19 | 0.52 | 100 trees; features: price, weight, volume | — |
| RF Tuned — Freight | 5.92 | 11.22 | 0.52 | Added `volumetric_weight` + `chargeable_weight`; log-transform on skewed cols | — |
| RF — GridSearch | 5.76 | 10.92 | 0.55 | `max_depth=20`, `max_features=log2`, `n_estimators=200` via 3-fold CV | Yes|
| RF — Order Value | 0.51 | — | 0.9976 | Order-level aggregates (`total_items`, `total_price`, `total_freight`) | Yes|

RF preferred for both targets. Order value model is near-perfect (R²=0.9976) — `total_price` + freight almost fully determine payment value.

> **Insight:** ~3.7% of items have freight ≥ product price — candidates for re-pricing, bundling incentives, or logistics renegotiation.

---

## 3. Customer Segmentation — Clustering

**Tables used:** `orders`, `order_items`, `orderPayment`, `orderReviews`, `products`, `orderTranslation`

**Features:** RFM (`recency`, `frequency`, `monetary`) + `avg_items_per_order`, `avg_freight`, `avg_review_score`, `preferred_payment`, `top_category`
**Preprocessing:** `log1p` on skewed RFM cols · Label Encoding · StandardScaler before KMeans

**Method:** KMeans (Elbow + Silhouette → K=2). Validated with Hierarchical Clustering (Ward linkage). PCA 2D + radar chart for segment profiling.

| Segment | Count | Profile | Specifics |
|---|---|---|---|
| High Value Buyers | 11,733 (12.6%) | Higher spend, repeat buyers, lower review scores | KMeans K=2; RFM + avg_items, avg_freight, avg_review; log1p + StandardScaler; validated with Hierarchical (Ward) |
| One-Time Buyers | 81,625 (87.4%) | Single low-value purchase, higher satisfaction | Majority cluster; PCA 2D + radar chart for profiling |

> **Insight:** 87% of customers buy only once — Olist is highly acquisition-dependent. Re-engaging the 12% high-value segment offers the best ROI without new acquisition spend.

---

## 4. Review Dissatisfaction Analysis — NLP

**Tables used:** `orderReviews` (`review_score`, `review_comment_message`)

**Pipeline:** Portuguese text cleaning → TF-IDF (5,000 features, bigrams, `min_df=5`) → Hybrid VADER labelling (VADER score + star-rating fallback for ambiguous reviews) → Theme classification: *Product Quality, Delivery Delay, Seller Behavior*

**Model:** Logistic Regression on TF-IDF features

| Class | Precision | Recall | F1 | Support | Specifics |
|---|---|---|---|---|---|
| Dissatisfied | 0.81 | 0.91 | 0.85 | 2,895 | TF-IDF (5k features, bigrams, `min_df=5`); Hybrid VADER labelling; `class_weight=balanced` |
| Satisfied | 0.95 | 0.88 | 0.91 | 5,464 | Same model |
| Weighted Avg | 0.90 | 0.89 | 0.89 | 8,359 | **Overall Accuracy: 89.25%** |

High recall (0.91) for the dissatisfied class — captures 91% of real complaints.

> **Insight:** Product Quality (55.5%) and Delivery Delays (32.5%) drive 88% of all bad reviews. At 1-star: 5,192 quality complaints and 2,795 delivery complaints. These two levers cover most of Olist's reputational risk.

---

## 5. Demand Forecasting — Time-Series

**Tables used:** `orders`, `order_items`, `products`, `orderTranslation`

**Setup:** Monthly order volume per category · Top 5 revenue categories · Training on last 10-month rolling window · `log1p` transform before fit, `expm1` back-transform after · 6-month test holdout

| Model | MAE (BRL) | RMSE (BRL) | Specifics | Chosen? |
|---|---|---|---|---|
| ARIMA | 80,970 | 99,013 | `order=(1,1,1)`; rolling 10-month window; log1p → expm1 back-transform | Yes|
| SARIMA | 265,877 | 281,391 | `seasonal_order=(1,1,1,12)` — added noise, hurt performance on this dataset | — |
| Prophet | 471,652 | 558,178 | Underestimated growth; insufficient data for seasonal decomposition in 10-month window | — |

Per-category unit forecasts: `health_beauty` MAE = 161.9 units · `watches_gifts` MAE = 51.7 units

> **Insight:** Demand is growth-driven, not seasonal. Models trained on full history badly underestimate current volumes. A rolling 10-month ARIMA gives sellers reliable 6-month inventory plans.

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-lightgrey?style=flat)
![statsmodels](https://img.shields.io/badge/statsmodels-TimeSeries-blue?style=flat)
![Prophet](https://img.shields.io/badge/Prophet-Meta-0064e0?style=flat)

| Category | Libraries |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| Machine learning | `scikit-learn` (RF, LR, KMeans, GridSearchCV, PCA) |
| NLP | `nltk`, `vaderSentiment`, `sklearn.TfidfVectorizer` |
| Time-series | `statsmodels` (ARIMA, SARIMA), `prophet` |
| Visualisation | `matplotlib`, `seaborn` |
| Geospatial | `geopy` |