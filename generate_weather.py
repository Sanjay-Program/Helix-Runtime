import csv
import random

def generate_weather_csv(filepath, num_rows=1000):
    # Set seed for reproducible fake data
    random.seed(42)
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Temp', 'Humidity', 'Pressure', 'Wind', 'TargetTemp'])
        
        for _ in range(num_rows):
            # Features (normalized between 0 and 1 for simplicity)
            temp = random.uniform(0.0, 1.0)
            humidity = random.uniform(0.0, 1.0)
            pressure = random.uniform(0.0, 1.0)
            wind = random.uniform(0.0, 1.0)
            
            # Target is a fake non-linear combination + some noise
            target = (0.5 * temp) + (0.2 * humidity) - (0.1 * wind) + random.uniform(0.0, 0.05)
            
            writer.writerow([f"{temp:.4f}", f"{humidity:.4f}", f"{pressure:.4f}", f"{wind:.4f}", f"{target:.4f}"])

if __name__ == '__main__':
    generate_weather_csv('data/weather_data.csv')
    print("Generated data/weather_data.csv with 1000 records.")
