import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
df = pd.read_csv("dataset/EventIQ_Ticket_Sales_Dataset.csv")

# print(df)

# print(df.isnull().sum())


df['Forecast_Demand'] = df['Forecast_Demand'].map({
'Low': 0,
'Medium': 1,
'High': 2
})

# print(df)

df['Event_Type'] = df['Event_Type'].astype('category').cat.codes

# Feature Selection 
X = df[['Ticket_Price', 'Event_Type', 'Occupancy_Rate']]

# Target
Y = df['Forecast_Demand']

# Split Data
X_train,X_test,Y_train,Y_test = train_test_split(
    X,
    Y,
    test_size = 0.2,
    random_state =3
)

print("Training:",len(X_train))
print("Testing:",len(X_test))


# Create Model

model = DecisionTreeClassifier()
# model = LOgicalRegression() 
# model = RandomForestClassifier() 
# model = SVC() 
# model = GaussianNB() 

# Train
model.fit(X_train, Y_train, )

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(Y_test, predictions)
print("Accuracy:", accuracy)



# ------------------ Prediction Code ------------------

price = float(input("Enter Ticket Price: "))
event_type = int(input("Enter Event Type (numeric): "))
occupancy = float(input("Enter Occupancy Rate: "))

# Create input data
event = pd.DataFrame({
    'Ticket_Price': [price],
    'Event_Type': [event_type],
    'Occupancy_Rate': [occupancy]
})

# Predict
result = model.predict(event)

# Output
demand_map = {0: "Low", 1: "Medium", 2: "High"}

print("Predicted Demand:", demand_map[result[0]])