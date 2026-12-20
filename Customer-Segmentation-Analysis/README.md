Customer Segmentation Analysis

Oasis Infobyte Data Analytics Internship

Project Overview

This project focuses on segmenting customers based on their purchasing behaviour using the Online Retail dataset. The goal is to identify different customer groups and provide business insights that can help improve customer retention and marketing strategies.

Dataset

- Dataset: Online Retail Dataset
- Source: UCI Machine Learning Repository
- Original records: 541,909
- Records after cleaning: 397,884
- Unique customers analysed: 4,338

Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

Project Workflow

1. Data loading and exploration
2. Handling missing Customer IDs
3. Removing cancelled transactions
4. Removing zero-price transactions
5. Calculating total transaction amounts
6. RFM Analysis:
   - Recency
   - Frequency
   - Monetary
7. Log transformation
8. Feature standardization using StandardScaler
9. Finding optimal clusters using the Elbow Method
10. Customer segmentation using K-Means clustering
11. Data visualization and business insights

Customer Segments

Segment| Customers| Percentage
Champions| 746| 17.20%
Regular Customers| 1,685| 38.84%
At-Risk Customers| 1,907| 43.96%

Key Business Insights

Champions

- Purchase frequently.
- Generate the highest average spending.
- Can be retained through loyalty programs and exclusive offers.

Regular Customers

- Purchase moderately.
- Can be encouraged to buy more frequently through personalized recommendations.

At-Risk Customers

- Have not purchased recently.
- Can be targeted with re-engagement campaigns and special discounts.

Project Files

- "notebooks/customer_segmentation.ipynb" — Complete analysis and visualizations.
- "data/Online Retail.xlsx" — Original dataset.
- "data/customer_segments.csv" — Customer segmentation results.
- "data/customer_segment_summary.csv" — Segment-level business insights.

Conclusion

K-Means clustering successfully divided 4,338 customers into three meaningful segments using RFM analysis. These findings can help businesses understand customer behaviour, improve retention and develop targeted marketing strategies.

Project completed as part of the Oasis Infobyte Data Analytics Internship.