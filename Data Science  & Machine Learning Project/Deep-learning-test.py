import pandas as pd

from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import load_model

import pickle


model = load_model("dl_train.h5")
scaler =pickle.load(open("dl_train.pkl","rb"))

price = float(input("Enter Ticket Price: "))
event_type = int(input("Enter Event Type (numeric): "))
occupancy = float(input("Enter Occupancy Rate: "))

new_event = pd.DataFrame({
'Ticket_Price': [price],
'Event_Type': [event_type],
'Occupancy_Rate': [occupancy]
})

new_event_scaled = scaler.transform(new_event)

prob = model.predict(new_event_scaled)
pred_class = prob.argmax()

demand_map = {0: "Low", 1: "Medium", 2: "High"}

print("Predicted Demand:", demand_map[pred_class])
print("Probabilities:", prob)