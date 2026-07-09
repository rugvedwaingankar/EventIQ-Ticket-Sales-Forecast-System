# EventIQ-Ticket-Sales-Forecast-System
Create a ticket demand prediction system for concerts , exibitions    and events. The dashboard includes booking trends, occupancy analytics,event popularity scores, and sales forecasts

# 🎟️ EventIQ Ticket Sales Forecast System

## 📌 Project Overview

The **EventIQ Ticket Sales Forecast System** is a Machine Learning and Deep Learning project that predicts ticket demand for events based on historical event data. The system classifies demand into **Low**, **Medium**, or **High**, helping event organizers make better pricing and planning decisions.

---

## 🎯 Objectives

* Analyze historical ticket sales data.
* Visualize sales trends and event performance.
* Train Machine Learning and Deep Learning models.
* Predict future ticket demand using event details.
* Save trained models for future predictions.

---

## 🚀 Features

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Ticket sales visualization
* Demand forecasting using Machine Learning
* Deep Learning model using TensorFlow/Keras
* Model saving and loading (`.h5` & `.pkl`)
* User input-based demand prediction

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* TensorFlow / Keras
* Matplotlib
* Seaborn
* Pickle

---

## 📂 Project Structure

```text
EventIQ/
│── dataset/
│     └── EventIQ_Ticket_Sales_Dataset.csv
│
│── EventIQ_Ticket_Sales_Forecast_System.py
│── sklearnlib.py
│── Deep-learning.py
│── Deep-learning-train.py
│── Deep-learning-test.py
│── dl_train.h5
│── dl_train.pkl
│── README.md
```

---

## 📊 Dataset Features

The model uses the following input features:

* Ticket Price
* Event Type
* Occupancy Rate

Target Variable:

* Forecast Demand

  * Low
  * Medium
  * High

---

## 🤖 Models Used

### Machine Learning

* Decision Tree Classifier
* Logistic Regression
* Random Forest Classifier
* Support Vector Machine (SVM)

### Deep Learning

* Sequential Neural Network
* Dense Hidden Layers
* ReLU Activation
* Softmax Output Layer
* Adam Optimizer

---

## ▶️ How to Run

### 1. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

### 2. Train the Deep Learning Model

```bash
python Deep-learning-train.py
```

### 3. Test the Saved Model

```bash
python Deep-learning-test.py
```

### 4. Run Complete Analysis

```bash
python EventIQ_Ticket_Sales_Forecast_System.py
```

---

## 📈 Output

The system predicts one of the following demand levels:

* 🟢 Low
* 🟡 Medium
* 🔴 High

It also provides:

* Ticket sales analysis
* Demand distribution
* Occupancy analysis
* Monthly sales trends
* Correlation heatmap
* Summary statistics

---

## 📌 Future Enhancements

* Web-based dashboard
* Real-time demand prediction
* Advanced Deep Learning models
* Hyperparameter tuning
* Model performance comparison
* Deployment using Flask or Streamlit

---

## 👨‍💻 Author

**Rugved Waingankar**

---

## 📄 License

This project is developed for educational and learning purposes.
