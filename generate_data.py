import csv
import random
import math

def generate_weather_data(filename, num_samples):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Temperature', 'Humidity', 'WindSpeed', 'Pressure', 'WillRain'])
        for _ in range(num_samples):
            temp = random.uniform(10.0, 40.0)
            humidity = random.uniform(30.0, 95.0)
            wind = random.uniform(0.0, 30.0)
            pressure = random.uniform(980.0, 1030.0)
            
            # Simple synthetic logic for rain
            score = (humidity * 0.5) - (pressure - 1000) * 2 + temp * 0.1
            rain = 1.0 if score > 50 else 0.0
            
            writer.writerow([f"{temp:.2f}", f"{humidity:.2f}", f"{wind:.2f}", f"{pressure:.2f}", rain])

generate_weather_data('weather_data.csv', 1000)
