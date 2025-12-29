import gpxpy
import gpxpy.gpx
import math
from datetime import timedelta
import argparse

"""
10K Runner Performance Analysis Tool
This module processes a GPX file representing a running activity and automatically calculates various performance metrics, 
adjusting for both elevation changes (using Minetti et al. 2002 energy cost model) and environmental factors (heat and humidity) based on Daniels' guidelines.

Workflow:
- Parse the GPX to extract point-to-point distances, elevation gain, and time deltas.
- Calculate the actual time and pace from the raw GPX data.
- Compute the metabolic cost across each segment using Minetti's polynomial model.
- Determine what the equivalent flat-terrain performance would have been.
- Optionally apply environmental corrections for temperature and humidity.
- Provide comprehensive performance metrics including actual, flat-equivalent, and normalized paces.

Usage example in a terminal:
python OuiRaceMinetti.py --gpx 10k.gpx --weight 68 --temp 20 --hum 60
Here is what you find for the 10k.gpx file :
Run Analysis:
Distance: 10.00 km
Elevation Gain: 132.8 m
Actual Time: 00:54:32
Actual Pace: 05:27/km
Flat-Equivalent Time: 00:53:42
Flat-Equivalent Pace: 05:22/km
Temperature: 20.0°C
Humidity: 60.0%
Normalized Time: 00:52:05
Normalized Pace: 05:12/km

Output Includes:
- Actual time and pace from your recorded run
- Flat-equivalent time and pace (what you would have achieved on flat terrain)
- Normalized time and pace (accounting for both terrain and environmental conditions)
- Total distance and elevation gain metrics

Potential enhancement with VO2 Max Calibration:
function calibrate_individual_efficiency(reference_runs[]):
    # Use a set of reference runs with known effort levels to calibrate individual efficiency
    total_correction_factor = 0
    
    for run in reference_runs:
        predicted_time = predict_flat_time(run.gpx_file)
        actual_flat_time = run.known_flat_time
        correction_factor = actual_flat_time / predicted_time
        total_correction_factor += correction_factor
    
    individual_efficiency = total_correction_factor / len(reference_runs)
    return individual_efficiency
    
function apply_vo2max_adjustment(pace, vo2max, reference_vo2max=50):
    # Adjust pace based on individual VO2 max relative to reference value
    # Literature suggests roughly linear relationship for trained runners
    vo2_factor = reference_vo2max / vo2max
    return pace * vo2_factor

This tool helps runners better understand their true performance level by removing the variables of course difficulty and weather conditions from the equation.
"""

# Minetti et al. (2002) Elevation Cost Model Coefficients
_MINETTI_COEFFS = {
    'a5': 155.4,
    'a4': -30.4,
    'a3': -43.3,
    'a2': 46.3,
    'a1': 19.5,
    'a0': 3.6
}

def minetti_cost(slope: float) -> float:
    """
    Calculate the metabolic cost (in J/kg/m) of running on a given grade.
    Uses the 5th-degree polynomial fit from Minetti et al. (2002).
    
    Parameters:
        slope (float): rise/run (decimal), positive uphill, negative downhill.
    Returns:
        float: Energy cost in joules per kilogram per meter.
    """
    g = slope
    # polynomial evaluation for metabolic cost
    return (
        _MINETTI_COEFFS['a5'] * g**5 +
        _MINETTI_COEFFS['a4'] * g**4 +
        _MINETTI_COEFFS['a3'] * g**3 +
        _MINETTI_COEFFS['a2'] * g**2 +
        _MINETTI_COEFFS['a1'] * g +
        _MINETTI_COEFFS['a0']
    )

def haversine_distance(lat1: float, lon1: float,
                       lat2: float, lon2: float) -> float:
    """
    Compute the great-circle distance between two latitude/longitude points.
    Uses the haversine formula. Returns distance in meters.
    """
    R = 6371000  # mean Earth radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def parse_gpx(file_path: str):
    """
    Read a GPX file and yield sequential segments.
    
    Each yielded tuple contains:
        - distance (m) between consecutive points
        - elevation gain (m) over that segment
        - elapsed time (s) between timestamps
    """
    with open(file_path, 'r') as f:
        gpx = gpxpy.parse(f)

    prev_point = None
    # Loop through every track/segment/point
    for track in gpx.tracks:
        for segment in track.segments:
            for point in segment.points:
                if prev_point:
                    dist = haversine_distance(
                        prev_point.latitude, prev_point.longitude,
                        point.latitude, point.longitude
                    )
                    elev_gain = point.elevation - prev_point.elevation
                    time_delta = (point.time - prev_point.time).total_seconds()
                    yield dist, elev_gain, time_delta
                prev_point = point

def calculate_total_metrics(file_path: str):
    """
    Calculate total distance, total time, and total elevation gain from a GPX file.
    
    Parameters:
        file_path (str): Path to the GPX file
        
    Returns:
        tuple: (total_distance_meters, total_time_seconds, total_elevation_gain_meters)
    """
    total_distance = 0.0
    total_time = 0.0
    total_elevation_gain = 0.0
    
    for dist, elev_gain, time_delta in parse_gpx(file_path):
        total_distance += dist
        total_time += time_delta
        total_elevation_gain += max(0, elev_gain)  # Only count positive elevation gain
    
    return total_distance, total_time, total_elevation_gain

def calculate_flat_equivalent_pace(file_path: str, weight_kg: float = 70.0):
    """
    Calculate what the runner's pace would be on flat ground based on GPX data.
    Uses Minetti's energy cost model to compute the equivalent flat pace.
    
    Parameters:
        file_path (str): Path to the GPX file
        weight_kg (float): Runner's weight in kg
        
    Returns:
        float: Equivalent flat ground pace in min/km
    """
    total_distance = 0.0
    total_energy_cost = 0.0
    total_time = 0.0
    cost_flat = minetti_cost(0.0)  # baseline cost on level ground
    
    # Process each segment to calculate energy cost
    for dist, elev_gain, time_delta in parse_gpx(file_path):
        if dist <= 0:
            continue
            
        slope = elev_gain / dist
        cost_slope = minetti_cost(slope)
        total_energy_cost += cost_slope * dist
        total_distance += dist
        total_time += time_delta
    
    # Calculate average observed pace (sec/m)
    observed_pace_sec_per_m = total_time / total_distance
    
    # Calculate average energy cost ratio
    avg_energy_cost_ratio = (total_energy_cost / total_distance) / cost_flat
    
    # Calculate equivalent flat pace (sec/m)
    flat_pace_sec_per_m = observed_pace_sec_per_m / avg_energy_cost_ratio
    
    # Convert to min/km
    flat_pace_min_per_km = (flat_pace_sec_per_m * 1000) / 60
    
    return flat_pace_min_per_km

def environmental_correction_factor(
    temperature_c: float,
    humidity_pct: float,
    t_optimal: float = 10.0
) -> float:
    """
    Compute an empirical performance penalty factor.

    Based on Daniels' rule-of-thumb:
      - ≈0.3% slower per °C above optimal (~10°C).
      - ≈0.1% slower per 10% RH above 50%.

    Returns a multiplier >1.0 to inflate pace.
    """
    # Temperature penalty: linear above t_optimal
    delta_t = max(0.0, temperature_c - t_optimal)
    temp_penalty = 1 + 0.003 * delta_t

    # Humidity penalty: linear above 50%
    delta_h = max(0.0, humidity_pct - 50)
    hum_penalty = 1 + 0.001 * (delta_h / 10)

    return temp_penalty * hum_penalty

def adjust_pace(
    file_path: str,
    weight_kg: float = 70.0,
    temperature_c: float = None,
    humidity_pct: float = None
) -> dict:
    """
    Analyze a GPX file to calculate actual pace, flat-equivalent pace, and normalized pace.
    
    Steps:
        1. Calculate the actual observed pace from the GPX file
        2. Calculate the flat-equivalent pace (what the runner would do on flat terrain)
        3. Apply environmental corrections if provided
        
    Parameters:
        file_path (str): Path to the GPX track.
        weight_kg (float): Runner mass, used in energy calculations.
        temperature_c (float, optional): Ambient °C for heat penalty.
        humidity_pct (float, optional): RH% for humidity penalty.
    
    Returns:
        dict: Dictionary with actual, flat-equivalent, and normalized times and paces
    """
    # Calculate total metrics
    total_distance, total_time, total_elevation_gain = calculate_total_metrics(file_path)
    
    # Calculate the flat-equivalent pace
    flat_pace_min_per_km = calculate_flat_equivalent_pace(file_path, weight_kg)
    
    # Calculate actual pace in min/km
    actual_pace_min_per_km = (total_time / 60) / (total_distance / 1000)
    
    # Calculate flat-equivalent time
    flat_equivalent_time = timedelta(minutes=flat_pace_min_per_km * (total_distance / 1000))
    
    # Calculate actual time
    actual_time = timedelta(seconds=total_time)
    
    # Apply environmental correction if provided
    normalized_pace = flat_pace_min_per_km
    normalized_time = flat_equivalent_time
    if temperature_c is not None and humidity_pct is not None:
        env_factor = environmental_correction_factor(temperature_c, humidity_pct)
        normalized_pace = flat_pace_min_per_km / env_factor
        normalized_time = timedelta(seconds=flat_equivalent_time.total_seconds() / env_factor)
    
    return {
        "total_distance_km": total_distance / 1000,
        "total_elevation_gain_m": total_elevation_gain,
        "actual_time": actual_time,
        "actual_pace_min_per_km": actual_pace_min_per_km,
        "flat_equivalent_time": flat_equivalent_time,
        "flat_equivalent_pace_min_per_km": flat_pace_min_per_km,
        "normalized_time": normalized_time,
        "normalized_pace_min_per_km": normalized_pace,
        "temperature_c": temperature_c,
        "humidity_pct": humidity_pct
    }

def format_time(td):
    """Format timedelta in HH:MM:SS format"""
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

def format_pace(minutes_per_km):
    """Format pace in MM:SS/km format"""
    total_minutes = minutes_per_km
    minutes = int(total_minutes)
    seconds = int((total_minutes - minutes) * 60)
    return f"{minutes:02d}:{seconds:02d}/km"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze running performance from GPX data with terrain and weather corrections"
    )
    parser.add_argument(
        "--gpx", required=True,
        help="Path to the GPX file"
    )
    parser.add_argument(
        "--weight", type=float, default=70.0,
        help="Runner's weight in kg (optional)"
    )
    parser.add_argument(
        "--temp", type=float,
        help="Ambient temperature in °C (optional)"
    )
    parser.add_argument(
        "--hum", type=float,
        help="Relative humidity in % (optional)"
    )
    
    args = parser.parse_args()
    
    result = adjust_pace(
        file_path=args.gpx,
        weight_kg=args.weight,
        temperature_c=args.temp,
        humidity_pct=args.hum
    )
    
    print(f"Run Analysis:")
    print(f"Distance: {result['total_distance_km']:.2f} km")
    print(f"Elevation Gain: {result['total_elevation_gain_m']:.1f} m")
    print(f"Actual Time: {format_time(result['actual_time'])}")
    print(f"Actual Pace: {format_pace(result['actual_pace_min_per_km'])}")
    print(f"Flat-Equivalent Time: {format_time(result['flat_equivalent_time'])}")
    print(f"Flat-Equivalent Pace: {format_pace(result['flat_equivalent_pace_min_per_km'])}")
    
    if result['temperature_c'] is not None and result['humidity_pct'] is not None:
        print(f"Temperature: {result['temperature_c']:.1f}°C")
        print(f"Humidity: {result['humidity_pct']:.1f}%")
        print(f"Normalized Time: {format_time(result['normalized_time'])}")
        print(f"Normalized Pace: {format_pace(result['normalized_pace_min_per_km'])}")

