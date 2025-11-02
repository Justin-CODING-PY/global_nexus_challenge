import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import os
import time
import re
import requests 
import json     
from datetime import datetime, date 

# === CORE LOGIC: DATA CLEANING (The "Anti-MITM" Shield)
# ===------------------------------------------------------------------===

@st.cache_data
def run_cleaning_pipeline_v2(data_path):
    """
    Main function to load, clean, and merge all data sources.
    This is the "anti-MITM" shield.
    v2: Renamed to bust cache.
    """
    
    AIRPORT_COLUMN_NAMES = [
        'id', 'name', 'city', 'country', 'iata', 'icao', 'lat', 'lon',
        'altitude', 'timezone', 'dst', 'tz', 'type', 'source'
    ]
    ROUTE_COLUMN_NAMES = [
        "airline", "airline_id", "src_iata", "src_id", "dst_iata", "dst_id", 
        "codeshare", "stops", "equipment"
    ]
    
    # 1. Load Ground Truth Data
    try:
        truth_airports = pd.read_csv(
            os.path.join(data_path, "openflights_airports.csv"),
            header=None, names=AIRPORT_COLUMN_NAMES, na_values=["\\N"], quotechar='"',
        )
        truth_airports['iata'] = truth_airports['iata'].astype(str).str.strip().str.upper()
    except FileNotFoundError:
        raise FileNotFoundError(f"FATAL ERROR: `openflights_airports.csv` not found in `data` folder.")
    except Exception as e:
        raise Exception(f"Error loading `openflights_airports.csv`: {e}")

    try:
        truth_routes = pd.read_csv(
            os.path.join(data_path, "openflights_routes.csv"),
            header=None, names=ROUTE_COLUMN_NAMES, na_values=["\\N"], quotechar='"',
        )
        truth_routes['src_iata'] = truth_routes['src_iata'].astype(str).str.strip().str.upper()
        truth_routes['dst_iata'] = truth_routes['dst_iata'].astype(str).str.strip().str.upper()
        truth_routes['stops'] = pd.to_numeric(truth_routes['stops'], errors='coerce').fillna(0).astype(int)
    except FileNotFoundError:
        raise FileNotFoundError(f"FATAL ERROR: `openflights_routes.csv` not found in `data` folder.")
    except Exception as e:
        raise Exception(f"Error loading `openflights_routes.csv`: {e}")

    try:
        truth_train = pd.read_csv(os.path.join(data_path, "global_train_stations.csv"))
        if 'latitude' in truth_train.columns and 'lat' not in truth_train.columns:
            truth_train = truth_train.rename(columns={'latitude': 'lat', 'longitude': 'lon'})
        if 'uic' in truth_train.columns:
            truth_train['uic'] = truth_train['uic'].astype(str).str.strip().str.upper()
    except FileNotFoundError:
        raise FileNotFoundError(f"FATAL ERROR: `global_train_stations.csv` not found in `data` folder.")

    # 2. Load Corrupted Challenge Data
    try:
        corrupt_airports = pd.read_csv(
            os.path.join(data_path, "airports.dat"),
            header=None, names=AIRPORT_COLUMN_NAMES, keep_default_na=False,
            na_values=["\\N", ""], on_bad_lines='skip', quotechar='"',
        )
        corrupt_airports['iata'] = corrupt_airports['iata'].astype(str).str.strip().str.upper()
    except pd.errors.EmptyDataError:
        print("WARNING: `airports.dat` is empty. Proceeding with ground truth data only.")
        corrupt_airports = pd.DataFrame(columns=AIRPORT_COLUMN_NAMES)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"FATAL ERROR: A challenge data file is missing: {e.filename}")

    try:
        corrupt_routes = pd.read_csv(
            os.path.join(data_path, "routes.dat"),
            header=None, names=ROUTE_COLUMN_NAMES, on_bad_lines='skip', quotechar='"',
        )
        corrupt_routes['src_iata'] = corrupt_routes['src_iata'].astype(str).str.strip().str.upper()
        corrupt_routes['dst_iata'] = corrupt_routes['dst_iata'].astype(str).str.strip().str.upper()
        corrupt_routes['stops'] = pd.to_numeric(corrupt_routes['stops'], errors='coerce').fillna(0).astype(int)
    except pd.errors.EmptyDataError:
        print("WARNING: `routes.dat` is empty. Proceeding with ground truth data only.")
        corrupt_routes = pd.DataFrame(columns=ROUTE_COLUMN_NAMES)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"FATAL ERROR: A challenge data file is missing: {e.filename}")

    try:
        corrupt_train = pd.read_csv(
            os.path.join(data_path, "train_stations.csv"), on_bad_lines='skip', quotechar='"',
        )
        if 'uic' in corrupt_train.columns:
            corrupt_train['uic'] = corrupt_train['uic'].astype(str).str.strip().str.upper()
    except pd.errors.EmptyDataError:
        print("WARNING: `train_stations.csv` is empty. Proceeding with ground truth data only.")
        corrupt_train = pd.DataFrame(columns=["uic", "name", "city", "country", "latitude", "longitude", "routes_count"])
    except FileNotFoundError as e:
        raise FileNotFoundError(f"FATAL ERROR: A challenge data file is missing: {e.filename}")
        
    try:
        corrupt_ferries = pd.read_csv(
            os.path.join(data_path, "ferry_ports.csv"), on_bad_lines='skip', quotechar='"',
        )
        if 'id' in corrupt_ferries.columns:
            corrupt_ferries['id'] = corrupt_ferries['id'].astype(str).str.strip().str.upper()
    except pd.errors.EmptyDataError:
        print("WARNING: `ferry_ports.csv` is empty. Proceeding with ground truth data only.")
        corrupt_ferries = pd.DataFrame(columns=["id", "name", "city", "country", "latitude", "longitude", "routes_count", "type", "true_type"])
    except FileNotFoundError as e:
        raise FileNotFoundError(f"FATAL ERROR: A challenge data file is missing: {e.filename}")
        
    # 3. Run Cleaning Functions
    clean_airports = clean_airport_data(corrupt_airports, truth_airports)
    clean_routes = clean_route_data(corrupt_routes, truth_routes)
    clean_train = clean_train_data(corrupt_train, truth_train)
    clean_ferries = clean_ferry_data(corrupt_ferries)
    
    src_counts = clean_routes['src_iata'].value_counts()
    dst_counts = clean_routes['dst_iata'].value_counts()
    route_counts = src_counts.add(dst_counts, fill_value=0).to_dict()

    # 4. Combine into single 'hubs_df'
    airports_df = clean_airports[['iata', 'name', 'city', 'country', 'lat', 'lon']].copy()
    airports_df.rename(columns={'iata': 'id'}, inplace=True)
    airports_df['type'] = 'Airport'
    airports_df['route_count'] = airports_df['id'].map(route_counts).fillna(0)

    train_df = clean_train[['uic', 'name', 'city', 'country', 'lat', 'lon']].copy()
    train_df.rename(columns={'uic': 'id'}, inplace=True)
    train_df['type'] = 'Train Station'
    train_df['route_count'] = 0 
    
    ferry_df = clean_ferries[['id', 'name', 'city', 'country', 'lat', 'lon']].copy()
    ferry_df.rename(columns={'uic': 'id'}, inplace=True)
    ferry_df['type'] = 'Ferry Port'
    ferry_df['route_count'] = 0 

    all_hubs = pd.concat([airports_df, train_df, ferry_df], ignore_index=True)
    
    all_hubs['lat'] = pd.to_numeric(all_hubs['lat'], errors='coerce')
    all_hubs['lon'] = pd.to_numeric(all_hubs['lon'], errors='coerce')
    
    all_hubs['id'] = all_hubs['id'].astype(str).str.strip().str.upper()
    all_hubs = all_hubs.dropna(subset=['id', 'lat', 'lon']) 
    all_hubs = all_hubs[all_hubs['id'] != '']
    all_hubs = all_hubs[all_hubs['id'] != 'NAN']
    all_hubs = all_hubs[all_hubs['id'] != 'NONE']
    all_hubs = all_hubs.drop_duplicates(subset=['id', 'name'])
    
    print(f"Data ready! {len(all_hubs)} hubs loaded.")
    return all_hubs, clean_routes

def clean_airport_data(corrupt, truth):
    truth.rename(columns={'lat': 'true_lat', 'lon': 'true_lon', 'iata': 'true_iata'}, inplace=True)
    truth = truth[['name', 'city', 'country', 'true_iata', 'true_lat', 'true_lon']].drop_duplicates()
    corrupt.loc[(corrupt['lat'] == 0) & (corrupt['lon'] == 0), ['lat', 'lon']] = np.nan
    corrupt_merged = corrupt.merge(
        truth[['true_iata', 'true_lat', 'true_lon']], 
        left_on='iata', right_on='true_iata', how='left'
    )
    corrupt_merged['lat'] = corrupt_merged['lat'].fillna(corrupt_merged['true_lat'])
    corrupt_merged['lon'] = corrupt_merged['lon'].fillna(corrupt_merged['true_lon'])
    corrupt_merged = corrupt_merged.drop(columns=['true_iata', 'true_lat', 'true_lon'])
    truth_missing = truth[~truth['true_iata'].isin(corrupt_merged['iata'])]
    truth_missing.rename(columns={'true_iata': 'iata', 'true_lat': 'lat', 'true_lon': 'lon'}, inplace=True)
    final_airports = pd.concat([corrupt_merged, truth_missing], ignore_index=True)
    final_airports = final_airports.dropna(subset=['iata', 'lat', 'lon'])
    final_airports = final_airports[final_airports['iata'] != '']
    final_airports = final_airports.drop_duplicates(subset=['iata'])
    return final_airports

def clean_route_data(corrupt, truth):
    clean_routes = truth.dropna(subset=['src_iata', 'dst_iata'])
    clean_routes = clean_routes[(clean_routes['src_iata'] != '') & (clean_routes['dst_iata'] != '')]
    corrupt_clean = corrupt.dropna(subset=['src_iata', 'dst_iata'])
    corrupt_clean = corrupt_clean[(corrupt_clean['src_iata'] != '') & (corrupt_clean['dst_iata'] != '')]
    if not corrupt_clean.empty:
        combined_routes = pd.concat([clean_routes, corrupt_clean], ignore_index=True)
    else:
        combined_routes = clean_routes.copy()
    combined_routes = combined_routes.drop_duplicates(subset=['src_iata', 'dst_iata', 'airline'])
    return combined_routes

def clean_train_data(corrupt, truth):
    if 'latitude' in corrupt.columns and 'lat' not in corrupt.columns:
        corrupt = corrupt.rename(columns={'latitude': 'lat', 'longitude': 'lon'})
    if 'uic' not in corrupt.columns:
        if 'lat' not in truth.columns: return pd.DataFrame(columns=['uic', 'name', 'city', 'country', 'lat', 'lon'])
        return truth.dropna(subset=['uic', 'lat', 'lon'])
    if 'uic' not in truth.columns:
        if 'lat' not in corrupt.columns: return pd.DataFrame(columns=['uic', 'name', 'city', 'country', 'lat', 'lon'])
        return corrupt.dropna(subset=['uic', 'lat', 'lon'])
    if not corrupt.empty:
        combined = pd.concat([truth, corrupt], ignore_index=True)
    else:
        combined = truth.copy()
    combined['uic'] = combined['uic'].astype(str)
    combined = combined.drop_duplicates(subset=['uic'])
    combined = combined.dropna(subset=['uic', 'lat', 'lon', 'name'])
    return combined

def clean_ferry_data(corrupt):
    if 'true_type' not in corrupt.columns:
        if corrupt.empty:
             return pd.DataFrame(columns=["id", "name", "city", "country", "latitude", "longitude", "routes_count", "type", "true_type"])
        corrupt['true_type'] = 'passenger'
    clean = corrupt[corrupt['true_type'] == 'passenger'].copy()
    clean.rename(columns={'latitude': 'lat', 'longitude': 'lon'}, inplace=True)
    clean = clean.dropna(subset=['id', 'lat', 'lon', 'name'])
    return clean

# === CORE LOGIC: ROUTING "AI"
# ===------------------------------------------------------------------===

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    distance = R * c
    return distance

# --- "SMART" MODEL CONSTANTS ---
CO2_PKM = {'Flight': 0.146, 'Train': 0.035, 'Ferry': 0.120, 'Drive': 0.171}
TRANSFER_TIME = {'Airport': 120, 'Train Station': 30, 'Ferry Port': 60}
COST_BASE = {'Flight': 100, 'Train': 40, 'Ferry': 30, 'Drive': 5}
COST_VAR_PKM = {'Flight': 0.08, 'Train': 0.12, 'Ferry': 0.08, 'Drive': 0.18}
TIME_FIXED_MIN = {'Flight': 60, 'Train': 20, 'Ferry': 30, 'Drive': 0}
TIME_CRUISE_SPEED = {'Flight': 800, 'Train': 150, 'Ferry': 40, 'Drive': 80}

# --- Predictive Seasonality Model Data ---
SEASONALITY_MULTIPLIER = {
    1: 1.1,  # Jan
    2: 1.0,  # Feb (Cheap)
    3: 1.1,  # Mar
    4: 1.2,  # Apr
    5: 1.3,  # May
    6: 1.5,  # Jun
    7: 1.6,  # Jul (Peak)
    8: 1.5,  # Aug
    9: 1.2,  # Sep
    10: 1.1, # Oct
    11: 1.3, # Nov
    12: 1.6  # Dec (Peak)
}
HOLIDAY_RANGES = [
    ((20, 12), (5, 1)) # Dec 20th to Jan 5th
]
HOLIDAY_SURCHARGE_USD = 150 

def is_holiday(travel_date):
    """Checks if a date falls within any holiday range."""
    for start, end in HOLIDAY_RANGES:
        start_date = date(travel_date.year, start[1], start[0])
        end_date = date(travel_date.year, end[1], end[0])
        
        if start_date > end_date: 
            if travel_date >= start_date or travel_date <= end_date:
                return True
        else: 
            if start_date <= travel_date <= end_date:
                return True
    return False
# --- END OF MODEL CONSTANTS ---


def get_best_travel_mode(attendee_hub, dest_hub, routes_df, travel_date):
    distance = haversine(attendee_hub['lat'], attendee_hub['lon'], dest_hub['lat'], dest_hub['lon'])

    if distance < 1: 
        return "Stay", 0, 0, 0, 0, 0 # Added stops
    
    mode = 'Drive' 
    travel_time = 0.0
    co2 = 0.0
    cost = 0.0
    stops = 0
    
    travel_month = travel_date.month
    season_multiplier = SEASONALITY_MULTIPLIER.get(travel_month, 1.0)
    holiday_surcharge = HOLIDAY_SURCHARGE_USD if is_holiday(travel_date) else 0
    
    
    if attendee_hub['type'] == 'Airport' and dest_hub['type'] == 'Airport':
        direct_flight = routes_df[
            (routes_df['src_iata'] == attendee_hub['id']) &
            (routes_df['dst_iata'] == dest_hub['id']) &
            (routes_df['stops'] == 0) 
        ]
        
        if not direct_flight.empty:
            mode = 'Flight (Direct)'
            stops = 0
            travel_time = TIME_FIXED_MIN['Flight'] + (distance / TIME_CRUISE_SPEED['Flight']) * 60 + TRANSFER_TIME['Airport']
            co2 = distance * CO2_PKM['Flight']
            base_cost = COST_BASE['Flight'] + (distance * COST_VAR_PKM['Flight'])
            cost = (base_cost * season_multiplier) + holiday_surcharge
            return mode, travel_time, co2, cost, distance, stops
        else:
            mode = 'Flight (1-stop)'
            stops = 1
            travel_time = TIME_FIXED_MIN['Flight'] + (distance / TIME_CRUISE_SPEED['Flight']) * 60 + TRANSFER_TIME['Airport'] + 180
            co2 = distance * CO2_PKM['Flight']
            base_cost = (COST_BASE['Flight'] + (distance * COST_VAR_PKM['Flight'])) * 1.20
            cost = (base_cost * season_multiplier) + holiday_surcharge
            return mode, travel_time, co2, cost, distance, stops

    if attendee_hub['type'] == 'Train Station' and dest_hub['type'] == 'Train Station':
        if distance < 800:
            mode = 'Train'
            stops = 0
            travel_time = TIME_FIXED_MIN[mode] + (distance / TIME_CRUISE_SPEED[mode]) * 60 + TRANSFER_TIME['Train Station']
            co2 = distance * CO2_PKM[mode]
            cost = COST_BASE[mode] + (distance * COST_VAR_PKM[mode])
            return mode, travel_time, co2, cost, distance, stops

    if attendee_hub['type'] == 'Ferry Port' and dest_hub['type'] == 'Ferry Port':
        if distance < 500:
            mode = 'Ferry'
            stops = 0
            travel_time = TIME_FIXED_MIN[mode] + (distance / TIME_CRUISE_SPEED[mode]) * 60 + TRANSFER_TIME['Ferry Port']
            co2 = distance * CO2_PKM[mode]
            cost = COST_BASE[mode] + (distance * COST_VAR_PKM[mode])
            return mode, travel_time, co2, cost, distance, stops

    # Fallback to driving
    mode = 'Drive'
    stops = 0
    travel_time = TIME_FIXED_MIN[mode] + (distance / TIME_CRUISE_SPEED[mode]) * 60 
    if dest_hub['type'] in TRANSFER_TIME:
        travel_time += TRANSFER_TIME[dest_hub['type']]
    co2 = distance * CO2_PKM[mode]
    cost = COST_BASE[mode] + (distance * COST_VAR_PKM[mode])
    return mode, travel_time, co2, cost, distance, stops


# --- "SMART" ARCHITECTURE ---
def run_slow_analysis(attendee_hubs_df, all_hubs, all_routes, analysis_sample_size, travel_date):
    """
    This is the SLOW part. It runs once when the button is pressed.
    It calculates distances and raw scores for all hubs.
    """
    attendee_hubs = attendee_hubs_df.to_dict('records')
    if not attendee_hubs:
        return pd.DataFrame()
        
    potential_hubs = all_hubs.copy()
    
    # --- NEW: "Smart Sampling" (Geographic Centroid Filtering) ---
    centroid_lat = attendee_hubs_df['lat'].mean()
    centroid_lon = attendee_hubs_df['lon'].mean()
    
    potential_hubs['dist_from_centroid'] = potential_hubs.apply(
        lambda row: haversine(centroid_lat, centroid_lon, row['lat'], row['lon']), 
        axis=1
    )
    
    if len(potential_hubs) > analysis_sample_size:
        potential_hubs = potential_hubs.sort_values(by='dist_from_centroid').head(analysis_sample_size)
    # --- End of Smart Sampling ---

    results = []
    if potential_hubs.empty:
        print("No potential hubs found after filtering.")
        return pd.DataFrame()

    progress_bar = st.progress(0, "Calculating Optimal Routes...")
    
    total_hubs = len(potential_hubs)
    for i, dest_hub in enumerate(potential_hubs.to_dict('records')):
        hub_results = {'id': dest_hub['id'], 'name': dest_hub['name'], 'city': dest_hub['city'],
                       'country': dest_hub['country'], 'type': dest_hub['type'],
                       'lat': dest_hub['lat'], 'lon': dest_hub['lon']}
        travel_details = []
        
        for attendee in attendee_hubs:
            mode, travel_time, co2, cost, dist, stops = get_best_travel_mode(attendee, dest_hub, all_routes, travel_date)
            travel_details.append({'attendee': attendee['id'], 'mode': mode, 'time_min': travel_time,
                                   'co2_kg': co2, 'cost_usd': cost, 'distance_km': dist, 'stops': stops})
            
        df_details = pd.DataFrame(travel_details)
        hub_results['avg_time'] = df_details['time_min'].mean()
        hub_results['total_co2'] = df_details['co2_kg'].sum()
        hub_results['avg_cost'] = df_details['cost_usd'].mean()
        hub_results['total_cost'] = df_details['cost_usd'].sum()
        hub_results['total_distance'] = df_details['distance_km'].sum()
        hub_results['time_variance'] = df_details['time_min'].var()
        hub_results['hub_score'] = dest_hub.get('route_count', 0)
        hub_results['avg_stops'] = df_details['stops'].mean()
        results.append(hub_results)
        
        if (i+1) % 25 == 0: 
            progress = (i + 1) / total_hubs
            progress_text = f"Analyzing {total_hubs} relevant hubs... ({i+1}/{total_hubs})"
            progress_bar.progress(progress, text=progress_text)

    progress_bar.progress(1.0, "Analysis complete!")
    time.sleep(1) 
    progress_bar.empty()
    
    if not results:
        print("No results found after analysis.")
        return pd.DataFrame()
        
    df_results = pd.DataFrame(results)
    
    # Normalize all scores (0-1, where 1 is *best*)
    df_results['norm_time'] = 1 - (df_results['avg_time'] - df_results['avg_time'].min()) / (df_results['avg_time'].max() - df_results['avg_time'].min() + 1e-6)
    df_results['norm_co2'] = 1 - (df_results['total_co2'] - df_results['total_co2'].min()) / (df_results['total_co2'].max() - df_results['total_co2'].min() + 1e-6)
    df_results['norm_cost'] = 1 - (df_results['total_cost'] - df_results['total_cost'].min()) / (df_results['total_cost'].max() - df_results['total_cost'].min() + 1e-6)
    df_results['norm_fairness'] = 1 - (df_results['time_variance'] - df_results['time_variance'].min()) / (df_results['time_variance'].max() - df_results['time_variance'].min() + 1e-6)
    df_results['norm_stops'] = 1 - (df_results['avg_stops'] - df_results['avg_stops'].min()) / (df_results['avg_stops'].max() - df_results['avg_stops'].min() + 1e-6)
    
    hub_max = df_results['hub_score'].max()
    hub_min = df_results['hub_score'].min()
    if (hub_max - hub_min) == 0:
        df_results['norm_hub'] = 0.5 
    else:
        df_results['norm_hub'] = (df_results['hub_score'] - hub_min) / (hub_max - hub_min + 1e-6)
    
    df_results.fillna(1.0, inplace=True)
    return df_results

def run_fast_analysis(raw_results_df, weights):
    """
    This is the FAST part. It runs instantly when you move a slider.
    It just applies weights to the pre-calculated scores.
    """
    if raw_results_df is None or raw_results_df.empty:
        return pd.DataFrame()
        
    df = raw_results_df.copy()
    
    df['final_score'] = (
        df['norm_time'] * weights['time'] +
        df['norm_co2'] * weights['co2'] +
        df['norm_cost'] * weights['cost'] +
        df['norm_fairness'] * weights['fairness'] +
        df['norm_hub'] * weights['hub'] +
        df['norm_stops'] * weights['stops'] 
    )
    
    return df.sort_values(by='final_score', ascending=False)

def get_winner_details(winner_hub_dict, attendee_hubs, all_routes, travel_date):
    """
    This is also FAST. It just calculates the routes for the ONE winner.
    """
    winner_travel_details = []
    for attendee in attendee_hubs:
        mode, travel_time, co2, cost, dist, stops = get_best_travel_mode(attendee, winner_hub_dict, all_routes, travel_date)
        winner_travel_details.append({'attendee': attendee['id'], 'mode': mode, 'time_min': travel_time,
                                      'co2_kg': co2, 'cost_usd': cost, 'distance_km': dist, 'stops': stops})
    
    return {
        'routes': winner_travel_details,
        'attendees': attendee_hubs,
        'hub': winner_hub_dict
    }

def create_winner_map(details):
    if not details:
        return None
    hub_loc = [details['hub']['lat'], details['hub']['lon']]
    m = folium.Map(location=hub_loc, zoom_start=4, tiles="cartodbdark_matter")
    folium.Marker(
        location=hub_loc,
        tooltip=f"WINNER: {details['hub']['name']} ({details['hub']['id']})",
        icon=folium.Icon(color='green', icon='trophy', prefix='fa')
    ).add_to(m)
    attendee_locs = []
    for i, route in enumerate(details['routes']):
        attendee = details['attendees'][i]
        att_loc = [attendee['lat'], attendee['lon']]
        attendee_locs.append(att_loc)
        folium.Marker(
            location=att_loc,
            tooltip=f"Attendee: {attendee['id']}",
            icon=folium.Icon(color='blue', icon='user', prefix='fa')
        ).add_to(m)
        line_color = {'Flight (Direct)': '#457B9D', 'Flight (1-stop)': '#A8DADC', 'Train': '#F1FAEE', 'Ferry': '#A8DADC', 'Drive': '#E63946'}.get(route['mode'], 'gray')
        folium.PolyLine(
            locations=[att_loc, hub_loc],
            color=line_color,
            weight=3,
            opacity=0.8,
            tooltip=f"{route['mode']}: {route['distance_km']:.0f} km, {route['time_min']:.0f} min, {route['stops']} stops"
        ).add_to(m)
    all_locs = [hub_loc] + attendee_locs
    m.fit_bounds(all_locs, padding=(30, 30))
    return m

# --- NEW AI FEATURE: Function to generate the prompt ---
def generate_ai_prompt(winner, top_5_hubs, attendee_list, weights):
    """Generates a text prompt for the Gemini API."""
    
    attendees_str = ", ".join(attendee_list)
    winner_str = f"{winner['name']} ({winner['id']}) in {winner['city']}, {winner['country']}"
    
    top_hubs_str = "\n".join([
        f"- {i+1}. {row['name']} (Score: {row['final_score']:.2f})" 
        for i, row in top_5_hubs.iterrows()
    ])
    
    weights_str = "\n".join([
        f"- {name.replace('_', ' ').title()}: {pct*100:.0f}%" 
        for name, pct in weights.items() if pct > 0
    ])

    # --- NEW: Re-themed to Nexus Core ---
    prompt = f"""
    You are a professional travel analyst for "Nexus Core". Your task is to write a concise, one-paragraph executive summary
    for a meeting plan.
    
    Here is the data:
    - ATTENDEES: {attendees_str}
    - WINNING LOCATION: {winner_str}
    - KEY METRICS FOR WINNER:
      - Average Travel Time: {winner['avg_time']:.0f} minutes
      - Average Stops: {winner['avg_stops']:.1f}
      - Total Cost: ${winner['total_cost']:.0f} USD
      - Total CO2: {winner['total_co2']:.0f} kg
    - PRIORITIES (Weights used):
    {weights_str}
    - TOP 5 RANKED HUBS:
    {top_hubs_str}
    
    Based on this data, write a one-paragraph summary. Start by clearly stating the winning location.
    Then, briefly explain *why* it won based on the key metrics and the user's priorities (especially cost, time, and stops).
    """
    return prompt

# --- NEW AI FEATURE: Function to call the Gemini API ---
def call_gemini_api(prompt):
    """
    Calls the Gemini API with the provided prompt and returns the text response.
    Uses synchronous 'requests' for simplicity in Streamlit.
    """
    api_key = ""  # This is handled by the environment, leave as ""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key={api_key}"
    
    headers = {'Content-Type': 'application/json'}
    payload = {
        "contents": [{
            "parts": [{"text": prompt}]
        }]
    }
    
    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=30)
        response.raise_for_status()
        result = response.json()
        text_response = result['candidates'][0]['content']['parts'][0]['text']
        return text_response
    
    except requests.exceptions.RequestException as e:
        print(f"Error calling Gemini API: {e}")
        return f"Error: Could not connect to the AI service. {e}"
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        print(f"Error parsing Gemini response: {e}")
        return f"Error: Could not understand the AI's response. {e}"


# === FRONTEND: STREAMLIT UI
# ===------------------------------------------------------------------===

# --- NEW: Re-themed to Nexus Core ---
st.set_page_config(
    page_title="Nexus Core",
    page_icon="⚡",
    layout="wide",
)

# --- NEW: Custom Dark/Purple Theme CSS ---
st.markdown("""
<style>
/* Base app styling */
[data-testid="stAppViewContainer"] {
    background-color: #111119;
}
[data-testid="stHeader"] {
    background-color: #111119;
}
[data-testid="stSidebar"] {
    background-color: #1a1a24;
    border-right: 1px solid #333340;
}
/* Text */
h1, h2, h3, h4, h5, h6, .st-emotion-cache-10trblm {
    color: #FFFFFF;
}
p, [data-testid="stMarkdown"] {
    color: #D3D3D7;
}
/* Main button pulse animation */
@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(159, 80, 255, 0.7); }
    70% { box-shadow: 0 0 0 10px rgba(159, 80, 255, 0); }
    100% { box-shadow: 0 0 0 0 rgba(159, 80, 255, 0); }
}
/* Main button styling */
[data-testid="stButton"] button[kind="primary"] {
    background-color: #9F50FF;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-weight: bold;
    transition: all 0.3s ease;
    animation: pulse 2s infinite; /* --- NEW: Add pulse animation --- */
}
[data-testid="stButton"] button[kind="primary"]:hover {
    background-color: #AF70FF;
    box-shadow: 0 0 15px rgba(159, 80, 255, 0.5);
}
[data-testid="stButton"] button[kind="primary"]:focus {
    background-color: #AF70FF;
    box-shadow: 0 0 15px rgba(159, 80, 255, 0.5);
}
/* Secondary button styling */
[data-testid="stButton"] button[kind="secondary"] {
    background-color: transparent;
    color: #9F50FF;
    border: 1px solid #9F50FF;
    border-radius: 8px;
}
[data-testid="stButton"] button[kind="secondary"]:hover {
    background-color: rgba(159, 80, 255, 0.1);
    color: #AF70FF;
    border-color: #AF70FF;
}
/* Make sliders purple */
[data-testid="stSlider"] [data-testid="stTickBar"] {
    background: #9F50FF;
}
[data-testid="stSlider"] [role="slider"] {
    background-color: #9F50FF;
}
/* Expander styling */
[data-testid="stExpander"] {
    background-color: #1a1a24;
    border: 1px solid #333340;
    border-radius: 8px;
}
[data-testid="stExpander"] summary {
    font-size: 1.1em;
    font-weight: bold;
    color: #FFFFFF;
}
/* Info box (AI summary) */
[data-testid="stInfo"] {
    background-color: #1a1a24;
    border: 1px solid #9F50FF;
    border-radius: 8px;
    color: #D3D3D7;
}
/* Metric card fade-in animation */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
[data-testid="stMetric"] {
    background-color: #1a1a24;
    border: 1px solid #333340;
    border-radius: 8px;
    padding: 15px;
    animation: fadeIn 0.5s ease-out;
}
[data-testid="stMetric"] label {
    color: #D3D3D7;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #FFFFFF;
    font-size: 2.2em;
}
/* Header fade-in animation */
[data-testid="stAppViewContainer"] > section > div:first-child > div:first-child > div:first-child > h1 {
    animation: fadeIn 0.5s ease-out;
}
</style>
""", unsafe_allow_html=True)


# --- Initialize session state ---
if 'raw_results' not in st.session_state:
    st.session_state.raw_results = None
if 'winner_details' not in st.session_state:
    st.session_state.winner_details = None
if 'valid_attendees' not in st.session_state:
    st.session_state.valid_attendees = []
if 'ai_report' not in st.session_state: 
    st.session_state.ai_report = None

# --- Load The Cleaned Data ---
DATA_PATH = "data"
ALL_HUBS = None
ALL_ROUTES = None

try:
    with st.spinner("Running Anti-MITM Data Pipeline... (This happens once)"):
        ALL_HUBS, ALL_ROUTES = run_cleaning_pipeline_v2(DATA_PATH)
except Exception as e:
    st.error(f"A fatal error occurred during data loading: {e}")
    st.error("Please check your data files in the `data` folder and restart.")
    st.stop()

if ALL_HUBS is None or ALL_ROUTES is None or ALL_HUBS.empty:
    st.error("Application failed to load data. Please check file paths and restart.")
else:
    # --- UI LAYOUT ---
    
    # --- NEW: Re-themed to Nexus Core ---
    st.header("⚡ Nexus Core")
    st.markdown("AI-Powered Meeting Point Optimization")
    error_placeholder = st.empty()

    with st.expander("Analysis Options & Weights"):
        st.subheader("2. Prioritization Weights")
        st.markdown("*(Move sliders to instantly update results)*")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            weights = {}
            weights['time'] = st.slider("Time Efficiency (Lowest Avg. Time)", 0, 100, 30)
            weights['stops'] = st.slider("Travel Convenience (Fewest Stops)", 0, 100, 20)
            weights['cost'] = st.slider("Cost Effectiveness (Lowest Total Cost)", 0, 100, 20)
            weights['co2'] = st.slider("Environmental Impact (Lowest CO2)", 0, 100, 10)
            weights['fairness'] = st.slider("Fairness (Lowest Time Variance)", 0, 100, 10)
            weights['hub'] = st.slider("Hub Attractiveness (Connectivity)", 0, 100, 10)
            
            total_weight = sum(weights.values())
            if total_weight > 0:
                weights = {k: v / total_weight for k, v in weights.items()}
        
        with col2:
            st.subheader("How are scores calculated?")
            st.markdown("""
            - **Time Efficiency:** Based on the *average travel time*.
            - **Travel Convenience:** Based on the *average number of stops*. (0=Direct, 1=Connection)
            - **Cost Effectiveness:** Uses a *Predictive Seasonality Model* based on your travel date.
            - **Environmental Impact:** Based on the *total combined CO₂ emissions*.
            - **Fairness:** Based on the *variance* in travel time.
            - **Hub Attractiveness:** Based on the *number of routes* at an airport.
            """)
        
        st.subheader("3. Analysis Accuracy")
        max_hubs = len(ALL_HUBS) 
        default_sample_size = min(1000, max_hubs) 
        
        analysis_sample_size = st.slider(
            "Analysis Accuracy (Hubs to check)", 
            min_value=250, 
            max_value=max_hubs, 
            value=default_sample_size, 
            step=250,
            help=f"Select how many of the *closest* {max_hubs:,} total hubs to analyze. More hubs = more accurate but slower."
        )
        
        st.subheader("4. Date of Travel")
        travel_date = st.date_input(
            "Select the approximate date of your meeting:",
            datetime.now().date(), # --- FIX: Use .date() to match is_holiday() ---
            help="This will affect the cost calculation based on seasonality and holidays."
        )

    with st.sidebar:
        st.header("1. Attendee Locations")
        attendee_input = st.text_area(
            "Enter Attendee Start Codes (IATA, UIC, or Port ID), comma-separated or on new lines:",
            "LHR, CDG, JFK",
            height=100,
            help="You can separate codes with commas or new lines."
        )
        
        st.header("Run Analysis")
        analyze_button = st.button("Find Best Location", type="primary", use_container_width=True)


    # --- MAIN AREA FOR RESULTS ---
    if analyze_button:
        error_placeholder.empty()
        st.session_state.ai_report = None
        
        # 1. Validate attendee codes
        attendee_codes_raw = re.split(r'[,\n]+', attendee_input)
        valid_attendees = [code.strip().upper() for code in attendee_codes_raw if code.strip()]
        
        all_hub_ids = set(ALL_HUBS['id'])
        unknown_codes = [code for code in valid_attendees if code not in all_hub_ids]
        valid_attendees = [code for code in valid_attendees if code in all_hub_ids]
        
        st.session_state.valid_attendees = valid_attendees
        
        if unknown_codes:
            error_placeholder.warning(f"Unknown codes: {', '.join(unknown_codes)}. Using valid entries only.")
        
        if not valid_attendees:
            error_placeholder.error("No valid attendee start locations provided.")
            st.session_state.raw_results = None 
        elif len(valid_attendees) < 2:
            error_placeholder.warning("Please enter at least two valid attendee locations.")
            st.session_state.raw_results = None
        else:
            error_placeholder.success(f"Found {len(valid_attendees)} valid hubs: {', '.join(valid_attendees)}. Starting analysis...")
            
            if len(set(valid_attendees)) == 1:
                st.toast("All attendees are at the same location!")
                winner_hub = ALL_HUBS[ALL_HUBS['id'] == valid_attendees[0]].iloc[0]
                
                simple_results = {
                    'id': winner_hub['id'], 'name': winner_hub['name'], 'city': winner_hub['city'],
                    'type': winner_hub['type'], 'avg_time': 0, 'total_co2': 0, 'total_cost': 0, 
                    'time_variance': 0, 'hub_score': winner_hub.get('route_count', 0), 
                    'norm_time': 1, 'norm_co2': 1, 'norm_cost': 1, 'norm_fairness': 1, 'norm_hub': 1,
                    'total_distance': 0, 'avg_stops': 0, 'norm_stops': 1
                }
                st.session_state.raw_results = pd.DataFrame([simple_results])
            
            else:
                # 2. Run the SLOW analysis
                st.toast(f"Analyzing {analysis_sample_size} hubs for {len(valid_attendees)} attendees...")
                
                attendee_hubs_df = ALL_HUBS[ALL_HUBS['id'].isin(valid_attendees)]
                
                raw_results_df = run_slow_analysis(
                    attendee_hubs_df, ALL_HUBS, ALL_ROUTES, analysis_sample_size, travel_date 
                )
                
                if raw_results_df.empty:
                    error_placeholder.error("No suitable meeting locations found based on your criteria.")
                    st.session_state.raw_results = None
                else:
                    st.session_state.raw_results = raw_results_df
    
    if st.session_state.raw_results is not None:
        try:
            # 1. Run the FAST analysis (apply weights)
            weighted_df = run_fast_analysis(st.session_state.raw_results, weights)
            
            if weighted_df.empty:
                st.error("No results to display. This might happen after an error.")
                st.stop()
                
            winner = weighted_df.iloc[0]
            
            # 2. Get details for the *current* winner (also fast)
            attendee_hubs = ALL_HUBS[ALL_HUBS['id'].isin(st.session_state.valid_attendees)].to_dict('records')
            winner_hub_dict = ALL_HUBS[ALL_HUBS['id'] == winner['id']].iloc[0].to_dict()
            winner_details = get_winner_details(winner_hub_dict, attendee_hubs, ALL_ROUTES, travel_date)
            
            # 3. Display Winner
            st.header(f"🏆 Your Optimal Hub: {winner['name']} ({winner['id']})")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Avg. Travel Time (min)", f"{winner['avg_time']:.0f}")
            with col2:
                st.metric("Avg. Stops", f"{winner['avg_stops']:.1f}")
            with col3:
                st.metric("Total Cost (USD)", f"${winner['total_cost']:.0f}")
            with col4:
                st.metric("Total CO₂ (kg)", f"{winner['total_co2']:.0f}")
            with col5:
                st.metric("Total Distance (km)", f"{winner['total_distance']:.0f}")
            
            # 4. Display Map
            st.subheader("Travel Route Visualization")
            winner_map = create_winner_map(winner_details)
            st_folium(winner_map, width=None, height=500, returned_objects=[])

            # 5. Display Top 10 List
            st.subheader("Top Meeting Locations")
            
            sort_by = st.selectbox(
                "Sort results by:",
                ("Final Score (Best)", "Lowest Cost", "Lowest Time", "Lowest Avg. Stops", "Lowest CO2", "Best Fairness (Lowest Variance)", "Best Hub (Most Routes)", "Lowest Total Distance")
            )
            
            sort_map = {
                "Final Score (Best)": ("final_score", False),
                "Lowest Cost": ("total_cost", True),
                "Lowest Time": ("avg_time", True),
                "Lowest Avg. Stops": ("avg_stops", True),
                "Lowest CO2": ("total_co2", True),
                "Best Fairness (Lowest Variance)": ("time_variance", True),
                "Best Hub (Most Routes)": ("hub_score", False),
                "Lowest Total Distance": ("total_distance", True)
            }
            
            sort_col, ascending = sort_map[sort_by]
            
            display_df = weighted_df.sort_values(by=sort_col, ascending=ascending)
            
            st.dataframe(display_df[[
                'final_score', 'id', 'name', 'city', 'type', 
                'avg_time', 'avg_stops', 'total_cost', 'total_co2', 'time_variance', 'hub_score', 'total_distance'
            ]].head(10), 
            use_container_width=True,
            hide_index=True 
            )
            
            # 6. Display Winner Rationale
            st.subheader("Detailed Itinerary for Winning Hub")
            itinerary_df = pd.DataFrame(winner_details['routes'])
            st.dataframe(itinerary_df[['attendee', 'mode', 'stops', 'time_min', 'cost_usd', 'co2_kg', 'distance_km']], use_container_width=True)
            
            # --- NEW AI FEATURE: AI Report Generator ---
            st.subheader("🤖 AI-Powered Executive Summary")
            
            if st.button("Generate AI Summary", type="secondary"):
                with st.spinner("AI is writing your report..."):
                    try:
                        ai_prompt = generate_ai_prompt(
                            winner, 
                            display_df.head(5), 
                            st.session_state.valid_attendees,
                            weights
                        )
                        report_text = call_gemini_api(ai_prompt)
                        st.session_state.ai_report = report_text
                    except Exception as e:
                        st.session_state.ai_report = f"An error occurred while generating the report: {e}"
            
            if st.session_state.ai_report:
                st.info(st.session_state.ai_report)
            # --- END OF NEW AI FEATURE ---

        except Exception as e:
            st.error(f"An error occurred while displaying results: {e}. Please try again.")
            st.session_state.raw_results = None

    elif not analyze_button:
        st.info("Enter attendee locations in the sidebar, then click 'Find Best Location' to begin.")

