import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/EventIQ_Ticket_Sales_Dataset.csv")

print(df.head())

#  Number of Records
print("Total Records:", df.shape[0])

#  Total Columns & Names
print("Total Columns:", df.shape[1])
print(df.columns)

# Check Missing Values
print(df.isnull().sum())

# Handle missing values:
df = df.dropna()  

# Top vs Bottom Events Difference
top = df.sort_values(by='Tickets_Sold', ascending=False).head(5)
low = df.sort_values(by='Tickets_Sold').head(5)

print("Top Events:\n", top)
print("Low Events:\n", low)

# ------------------------------//Analysis//-------------------------------------

# Average Ticket Price
print("Avg Ticket Price:", df['Ticket_Price'].mean())

# Average Tickets Sold
print("Avg Tickets Sold:", df['Tickets_Sold'].mean())

# Max Tickets Sold
print("Max Tickets Sold:", df['Tickets_Sold'].max())

# -------------------------------//Difference//-------------------------------------

# High Demand vs Low Demand Difference
df['Forecast_Demand'].value_counts()

# -----------------------------//Event Type Analysis//-----------------------------

# Total Tickets Sold per Event Type
print(df.groupby('Event_Type')['Tickets_Sold'].sum())

# Bar Graph
df.groupby('Event_Type')['Tickets_Sold'].sum().plot(kind='bar')
plt.title("Tickets Sold by Event Type")
plt.show()

# ------------------------------//COMPARISON ANALYSIS//--------------------------------

# Count of Forecast Demand
demand_count = df['Forecast_Demand'].value_counts()
print(demand_count)

# Pie Chart
demand_count.plot(kind='pie', autopct='%1.1f%%')
plt.title("Demand Distribution")
plt.show()




# ------------------------------//Time Analysis//-------------------------------------

# Monthly Sales
print(df.groupby('Event_Month')['Tickets_Sold'].sum())

# Line Graph
df.groupby('Event_Month')['Tickets_Sold'].sum().plot()
plt.title("Monthly Ticket Sales")
plt.show()

# Price Analysis
sns.histplot(df['Ticket_Price'], kde=True)
plt.title("Ticket Price Distribution")
plt.show()

# Occupancy Analysis
print("Avg Occupancy Rate:", df['Occupancy_Rate'].mean())


occupancy = df.groupby('Event_Type')['Occupancy_Rate'].mean()
print(occupancy)
# Bar Graph
occupancy.plot(kind='bar')
plt.title("Occupancy Rate by Event Type")
plt.show()

# Heatmap
corr = df.corr(numeric_only=True)

plt.figure(figsize=(12,8))
sns.heatmap(corr, annot=False, cmap='coolwarm')
plt.show()

# ------------------------------//Summary Statistics//-------------------------------------

summary = df.groupby('Event_Type').agg({
    'Ticket_Price':'mean',
    'Tickets_Sold':'mean',
    'Occupancy_Rate':'mean',
    'Revenue':'mean'
})

print(summary)


# ------------------------------//Final Summary (Short & Based on Analysis)//------------------------------

print("\n----- FINAL SUMMARY -----")

print(f"""
Total Records: {df.shape[0]}
Total Columns: {df.shape[1]}

Average Ticket Price: {df['Ticket_Price'].mean():.2f}
Average Tickets Sold: {df['Tickets_Sold'].mean():.2f}
Maximum Tickets Sold: {df['Tickets_Sold'].max()}

Most Demand Category:
{df['Forecast_Demand'].value_counts().idxmax()}

Top Performing Event Type (by sales):
{df.groupby('Event_Type')['Tickets_Sold'].sum().idxmax()}

Average Occupancy Rate:
{df['Occupancy_Rate'].mean():.2f}

Peak Sales Month:
{df.groupby('Event_Month')['Tickets_Sold'].sum().idxmax()}

Conclusion:
High ticket sales are observed in specific event types and peak months.
Demand is mostly {df['Forecast_Demand'].value_counts().idxmax()}, and occupancy rate shows effective capacity utilization.
""")

