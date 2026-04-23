import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_airline_data(output_dir='data'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. Airports and Routes Data
    airports_data = {
        'IATA_Code': ['BOM', 'DEL', 'BLR', 'MAA', 'CCU', 'HYD', 'PNQ', 'AMD', 'GOI', 'COK'],
        'City': ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Pune', 'Ahmedabad', 'Goa', 'Kochi'],
        'Country': ['India'] * 10,
        'Latitude': [19.0896, 28.5562, 13.1986, 12.9941, 22.6547, 17.2403, 18.5822, 23.0734, 15.3800, 10.1520],
        'Longitude': [72.8656, 77.1000, 77.7066, 80.1709, 88.4467, 78.4298, 73.9197, 72.6347, 73.8300, 76.3910],
        'Type': ['International', 'International', 'International', 'International', 'International', 'International', 'Domestic', 'Domestic', 'Domestic', 'Domestic']
    }
    df_airports = pd.DataFrame(airports_data)
    df_airports.to_csv(f'{output_dir}/airports.csv', index=False)

    # 2. Flight Records (historical operations)
    airlines = ['IndiGo', 'Air India', 'Vistara', 'SpiceJet', 'Akasa Air', 'Air India Express']
    n_flights = 100000
    start_date = datetime(2023, 1, 1)
    
    flight_data = {
        'Flight_ID': [f'FL-{10000+i}' for i in range(n_flights)],
        'Airline': [random.choice(airlines) for i in range(n_flights)],
        'Origin': [random.choice(df_airports['IATA_Code']) for i in range(n_flights)],
    }
    
    # Ensure Origin != Destination
    flight_data['Destination'] = [random.choice([a for a in df_airports['IATA_Code'] if a != o]) for o in flight_data['Origin']]
    
    # Dates spanning 1 year
    dates = [start_date + timedelta(days=random.randint(0, 364), hours=random.randint(0, 23), minutes=random.randint(0, 59)) for _ in range(n_flights)]
    flight_data['Scheduled_Departure'] = dates
    
    # Day of week, Month for ML
    df_flights = pd.DataFrame(flight_data)
    df_flights['Day_of_Week'] = df_flights['Scheduled_Departure'].dt.day_name()
    df_flights['Month'] = df_flights['Scheduled_Departure'].dt.month_name()
    df_flights['Hour'] = df_flights['Scheduled_Departure'].dt.hour
    
    # Simulate Delays (Target Variable)
    # Delays depend on: Hour (late night/early morning less likely), Month (monsoon/winter fog), Airline
    def simulate_delay(row):
        base_delay = 5 # minutes
        # Hour factor (peak hours 8-10, 17-20)
        if 8 <= row['Hour'] <= 10 or 17 <= row['Hour'] <= 20:
            base_delay += random.randint(10, 40)
        # Season factor (Monsoon: June-Aug, Fog: Dec-Jan)
        if row['Month'] in ['June', 'July', 'August', 'December', 'January']:
            base_delay += random.randint(5, 30)
        # Airline factor
        if row['Airline'] in ['SpiceJet', 'Air India']:
            base_delay += random.randint(5, 20)
        
        # Random variation
        delay = base_delay + random.normalvariate(0, 15)
        return max(0, int(delay))

    df_flights['Dep_Delay'] = df_flights.apply(simulate_delay, axis=1)
    df_flights['Arr_Delay'] = df_flights['Dep_Delay'] + random.randint(-10, 20)
    df_flights['Is_Delayed'] = (df_flights['Dep_Delay'] > 15).astype(int)
    
    # Delay Causes
    causes = ['Weather', 'Carrier', 'NAS', 'Security', 'Late Aircraft']
    def assign_cause(row):
        if row['Is_Delayed']:
            return random.choice(causes)
        return 'None'
    
    df_flights['Delay_Cause'] = df_flights.apply(assign_cause, axis=1)
    
    # Cancellations (approx 2%)
    df_flights['Cancelled'] = np.random.choice([0, 1], size=n_flights, p=[0.98, 0.02])
    df_flights.to_csv(f'{output_dir}/flights.csv', index=False)

    # 3. Pricing Data
    n_prices = 50000
    pricing_data = {
        'Route': [f"{row['Origin']}-{row['Destination']}" for _, row in df_flights.sample(n_prices).iterrows()],
        'Class': [random.choice(['Economy', 'Premium Economy', 'Business']) for _ in range(n_prices)],
        'Booking_Date': [start_date + timedelta(days=random.randint(0, 300)) for _ in range(n_prices)],
    }
    df_pricing = pd.DataFrame(pricing_data)
    df_pricing['Travel_Date'] = df_pricing['Booking_Date'] + pd.to_timedelta(np.random.randint(1, 60, size=n_prices), unit='D')
    df_pricing['Days_to_Departure'] = (df_pricing['Travel_Date'] - df_pricing['Booking_Date']).dt.days
    
    def calculate_fare(row):
        base = 3500
        if 'Business' in row['Class']: base = 15000
        elif 'Premium' in row['Class']: base = 7000
        
        # Advance booking discount
        discount = max(0, (row['Days_to_Departure'] / 60) * 0.3 * base)
        fare = base - discount + random.randint(-500, 1000)
        
        # Seasonality (peak festival season Oct-Nov)
        if row['Travel_Date'].month in [10, 11, 12]:
            fare *= 1.4
            
        return int(fare)

    df_pricing['Fare_INR'] = df_pricing.apply(calculate_fare, axis=1)
    df_pricing.to_csv(f'{output_dir}/pricing.csv', index=False)

    # 4. Airport Specific Data (Deep Dive - BOM)
    hours = list(range(24))
    ops_data = []
    for h in hours:
        passengers = random.randint(1000, 5000) if 6 <= h <= 22 else random.randint(100, 800)
        flights_count = random.randint(10, 40) if 6 <= h <= 22 else random.randint(2, 10)
        ops_data.append({
            'Hour': h,
            'Terminal': random.choice(['T1', 'T2']),
            'Passenger_Flow': passengers,
            'Flights_Count': flights_count,
            'Revenue_Estimate': passengers * 500 # rough UDF/Aeronautical charge
        })
    df_ops = pd.DataFrame(ops_data)
    df_ops.to_csv(f'{output_dir}/airport_ops_bom.csv', index=False)

    print(f"Data generation complete! Files saved to {output_dir}/")

if __name__ == "__main__":
    generate_airline_data()
