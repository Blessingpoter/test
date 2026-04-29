import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, accuracy_score,
                             classification_report, confusion_matrix,
                             roc_curve, auc)
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from mlxtend.frequent_patterns import apriori, association_rules

# =============================================================================
# 1. LOAD & CLEAN DATA
# =============================================================================

df = pd.read_csv(
    r"C:\Users\B01850029\OneDrive - University of the West of Scotland\Documents\Data-Mining-and-BI\Coursework\online_retail_II.csv",
    encoding="latin-1",
    dtype={'Invoice': str}
)

df.dropna(subset=['Customer ID', 'Description'], inplace=True)
df.drop(df[df['Invoice'].astype(str).str.startswith('C')].index, inplace=True)
df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], format='mixed', dayfirst=False)
df['Revenue'] = df['Quantity'] * df['Price']

# =============================================================================
# 2. UNIVARIATE & BIVARIATE EDA
# =============================================================================

# Log transforms for skewed distributions
df['Log_Revenue'] = np.log1p(df['Revenue'])
df['Log_Quantity'] = np.log1p(df['Quantity'])

# --- Log Revenue & Log Quantity distributions side by side ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df['Log_Revenue'], bins=50, color='steelblue', edgecolor='white')
axes[0].set_title("Log Revenue Distribution")
axes[0].set_xlabel("Log Revenue")
axes[0].set_ylabel("Frequency")

axes[1].hist(df['Log_Quantity'], bins=50, color='coral', edgecolor='white')
axes[1].set_title("Log Quantity Distribution")
axes[1].set_xlabel("Log Quantity")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.show()

# Correlation
correlation = df[['Quantity', 'Revenue']].corr()
print(correlation)

# --- Correlation heatmap ---
plt.figure(figsize=(6, 4))
sns.heatmap(df[['Quantity', 'Price', 'Revenue']].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# --- Quantity vs Revenue scatter ---
plt.figure(figsize=(8, 5))
plt.scatter(df['Quantity'], df['Revenue'], alpha=0.3, s=5, color='steelblue')
plt.title("Quantity vs Revenue")
plt.xlabel("Quantity")
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()

# Monthly sales trend
monthly_sales = df.groupby(df['InvoiceDate'].dt.to_period('M'))['Revenue'].sum()

# --- Monthly sales line chart ---
plt.figure(figsize=(12, 5))
monthly_sales.plot(color='steelblue', marker='o', linewidth=2)
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Top countries (with and without UK)
top_countries = df.groupby('Country')['Revenue'].sum().sort_values(ascending=False).head(10)
top_countries_no_uk = top_countries.drop('United Kingdom', errors='ignore')

# --- Top 10 countries by revenue (with and without UK) ---
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

top_countries.plot(kind='bar', ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title("Top 10 Countries by Revenue")
axes[0].set_xlabel("Country")
axes[0].set_ylabel("Total Revenue")
axes[0].tick_params(axis='x', rotation=45)

top_countries_no_uk.plot(kind='bar', ax=axes[1], color='coral', edgecolor='white')
axes[1].set_title("Top Countries by Revenue (Excluding UK)")
axes[1].set_xlabel("Country")
axes[1].set_ylabel("Total Revenue")
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()

# Top products and customers
# Strip non-product line items before aggregating
non_products = ['POSTAGE', 'Manual', 'DOTCOM POSTAGE', 'Adjust bad debt']
top_products = (df[~df['Description'].str.strip().isin(non_products)]
                .groupby('Description')['Revenue']
                .sum()
                .sort_values(ascending=False)
                .head(10))
top_customers = df.groupby('Customer ID')['Revenue'].sum().sort_values(ascending=False).head(10)

# --- Top 10 products ---
plt.figure(figsize=(12, 5))
top_products.plot(kind='bar', color='steelblue', edgecolor='white')
plt.title("Top 10 Products by Revenue")
plt.xlabel("Product")
plt.ylabel("Revenue")
plt.xticks(rotation=60, ha='right')
plt.tight_layout()
plt.show()

# --- Top 10 customers ---
plt.figure(figsize=(10, 5))
top_customers.plot(kind='bar', color='coral', edgecolor='white')
plt.title("Top 10 Customers by Revenue")
plt.xlabel("Customer ID")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Sales by day of week
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
df['Day'] = df['InvoiceDate'].dt.day_name()
sales_by_day = df.groupby('Day')['Revenue'].sum().reindex(day_order)

# --- Sales by day of week ---
plt.figure(figsize=(10, 5))
sales_by_day.plot(kind='bar', color='mediumseagreen', edgecolor='white')
plt.title("Revenue by Day of Week")
plt.xlabel("Day")
plt.ylabel("Total Revenue")
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()

# =============================================================================
# 3. RFM SEGMENTATION & CLUSTERING
# =============================================================================

snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('Customer ID').agg(
    Recency=('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
    Frequency=('Invoice', 'nunique'),
    Monetary=('Revenue', 'sum')
)

print(rfm.head())

# Scale RFM features
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# --- Elbow Method ---
wcss = []
for i in range(1, 8):
    km = KMeans(n_clusters=i, random_state=42, n_init=10)
    km.fit(rfm_scaled)
    wcss.append(km.inertia_)

plt.figure()
plt.plot(range(1, 8), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# --- KMeans with n_init set explicitly (suppresses future warnings) ---
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

print(rfm.head(10))
print(rfm.groupby('Cluster').mean())

# Silhouette Score
score = silhouette_score(rfm_scaled, rfm['Cluster'])
print("Silhouette Score:", score)

# Cluster scatter plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
scatter1 = axes[0].scatter(rfm['Recency'], rfm['Monetary'], c=rfm['Cluster'], cmap='tab10')
axes[0].set_title("Recency vs Monetary by Cluster")
axes[0].set_xlabel("Recency")
axes[0].set_ylabel("Monetary")
plt.colorbar(scatter1, ax=axes[0])

scatter2 = axes[1].scatter(rfm['Frequency'], rfm['Monetary'], c=rfm['Cluster'], cmap='tab10')
axes[1].set_title("Frequency vs Monetary by Cluster")
axes[1].set_xlabel("Frequency")
axes[1].set_ylabel("Monetary")
plt.colorbar(scatter2, ax=axes[1])

plt.tight_layout()
plt.show()

# =============================================================================
# 4. CLASSIFICATION — HIGH-VALUE CUSTOMER PREDICTION
#    FIX: All three RFM features used (was missing Monetary)
#    FIX: Features scaled before classification
#    ADD:  Cross-validation + GridSearchCV tuning
# =============================================================================

customer_revenue = df.groupby('Customer ID')['Revenue'].sum().reset_index()
threshold = customer_revenue['Revenue'].median()
customer_revenue['HighValue'] = (customer_revenue['Revenue'] > threshold).astype(int)

rfm_reset = rfm.reset_index()
model_data = pd.merge(rfm_reset, customer_revenue[['Customer ID', 'HighValue']], on='Customer ID')

# Use only Recency and Frequency — Monetary IS the target (revenue sum),
# so including it causes data leakage and artificially perfect scores.
X = model_data[['Recency', 'Frequency']]
y = model_data['HighValue']

# Scale features for classification
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# --- Logistic Regression with tuned C ---
lr_params = {'C': [0.01, 0.1, 1, 10, 100]}
lr_grid = GridSearchCV(LogisticRegression(max_iter=1000), lr_params, cv=5, scoring='accuracy')
lr_grid.fit(X_train, y_train)
best_lr = lr_grid.best_estimator_
print(f"Best LR params: {lr_grid.best_params_}")

y_pred_lr = best_lr.predict(X_test)
print("\nLogistic Regression:")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# Cross-validation score
lr_cv = cross_val_score(best_lr, X_scaled, y, cv=5, scoring='accuracy')
print(f"LR 5-Fold CV Accuracy: {lr_cv.mean():.4f} (+/- {lr_cv.std():.4f})")

# --- Random Forest with tuned hyperparameters ---
rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, scoring='accuracy')
rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_
print(f"\nBest RF params: {rf_grid.best_params_}")

y_pred_rf = best_rf.predict(X_test)
print("\nRandom Forest:")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# Cross-validation score
rf_cv = cross_val_score(best_rf, X_scaled, y, cv=5, scoring='accuracy')
print(f"RF 5-Fold CV Accuracy: {rf_cv.mean():.4f} (+/- {rf_cv.std():.4f})")

# Feature importances (Random Forest)
feature_names = ['Recency', 'Frequency']
importances = best_rf.feature_importances_
plt.figure()
plt.barh(feature_names, importances)
plt.title("Random Forest Feature Importances")
plt.xlabel("Importance")
plt.show()

# =============================================================================
# 5. ROC CURVE
# =============================================================================

y_prob_lr = best_lr.predict_proba(X_test)[:, 1]
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
auc_lr = auc(fpr_lr, tpr_lr)

y_prob_rf = best_rf.predict_proba(X_test)[:, 1]
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
auc_rf = auc(fpr_rf, tpr_rf)

plt.figure()
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.4f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.4f})")
plt.plot([0, 1], [0, 1], 'k--', label="Random Baseline")
plt.legend()
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.tight_layout()
plt.show()

print("Logistic Regression AUC:", auc_lr)
print("Random Forest AUC:", auc_rf)

# =============================================================================
# 6. ASSOCIATION RULE MINING
# =============================================================================

basket_df = df[~df['Description'].str.strip().isin(non_products)]
basket = basket_df.groupby(['Invoice', 'Description'])['Quantity'].sum().unstack().fillna(0)
basket = (basket > 0)  # Boolean dtype — removes deprecation warning

frequent_items = apriori(basket, min_support=0.02, use_colnames=True)
rules = association_rules(frequent_items, metric="lift", min_threshold=1)

top_rules = rules.sort_values(by='confidence', ascending=False).head(5)
print(top_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

plt.figure(figsize=(20, 6))
plt.barh(range(len(top_rules)), top_rules['confidence'], color='skyblue')
plt.yticks(
    range(len(top_rules)),
    [f"{list(a)} → {list(c)}" for a, c in zip(top_rules['antecedents'], top_rules['consequents'])]
)
plt.xlabel('Confidence')
plt.title('Top Association Rules by Confidence')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()