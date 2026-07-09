from flask import Flask, render_template, request

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
def submit():
    ticket_price = request.form['ticketPrice']
    event_type = request.form['eventType']
    occupancy_rate = request.form['occupancyRate']

    print(f"Ticket Price: {ticket_price}")
    print(f"Event Type: {event_type}")
    print(f"Occupancy Rate: {occupancy_rate}")

    return f"""
    <h2>Prediction Input</h2>
    <p>Ticket Price: {ticket_price}</p>
    <p>Event Type: {event_type}</p>
    <p>Occupancy Rate: {occupancy_rate}</p>
    """

if __name__ == '__main__':
    app.run(debug=True)