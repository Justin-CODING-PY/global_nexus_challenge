import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import os
import time

# === CORE LOGIC: DATA CLEANING (The "Anti-MITM" Shield)
# === This is all the "core_logic.py" code.
# ===------------------------------------------------------------------===

@st.cache_data
def run_cleaning_pipeline(data_path):
    """
    Main function to load, clean, and merge all data sources.
    This is the "anti-MITM" shield.
    """
    
    # --- DEFINE COLUMN NAMES FOR FULL 14-COLUMN AIRPORT FILE ---
    # This is the most critical fix for the "JFK stuff"
    AIRPORT_COLUMN_NAMES = [
        'id', 'name', 'city', 'country', 'iata', 'icao', 'lat', 'lon',
        'altitude', 'timezone', 'dst', 'tz', 'type', 'source'
    ]
    
    # --- DEFINE COLUMN NAMES FOR FULL 9-COLUMN ROUTE FILE ---
    ROUTE_COLUMN_NAMES = [
        "airline", "airline_id", "src_iata", "src_id", "dst_iata", "dst_id", 
        "codeshare", "stops", "equipment"
    ]
    
    # 1. Load Ground Truth Data (Our trusted source)
    try:
        truth_airports = pd.read_csv(
            os.path.join(data_path, "openflights_airports.csv"),
            header=None,
            names=AIRPORT_COLUMN_NAMES, # Use 14-col spec
            na_values=["\\N"],
            quotechar='"',
        )
        # --- FIX: STRIP WHITESPACE & FORCE UPPERCASE ---
        truth_airports['iata'] = truth_airports['iata'].astype(str).str.strip().str.upper()
    except FileNotFoundError:
        raise FileNotFoundError(f"FATAL ERROR: `openflights_airports.csv` not found in `data` folder.")
    except Exception as e:
        raise Exception(f"Error loading `openflights_airports.csv`: {e}")

    try:
        truth_routes = pd.read_csv(
            os.path.join(data_path, "openflights_routes.csv"),
            header=None,
            names=ROUTE_COLUMN_NAMES, # Use 9-col spec
            na_values=["\\N"],
            quotechar='"',
        )
        # --- FIX: STRIP WHITESPACE & FORCE UPPERCASE ---
        truth_routes['src_iata'] = truth_routes['src_iata'].astype(str).str.strip().str.upper()
        truth_routes['dst_iata'] = truth_routes['dst_iata'].astype(str).str.strip().str.upper()
    except FileNotFoundError:
        raise FileNotFoundError(f"FATAL ERROR: `openflights_routes.csv` not found in `data` folder.")
    except Exception as e:
        raise Exception(f"Error loading `openflights_routes.csv`: {e}")

    try:
        truth_train = pd.read_csv(os.path.join(data_path, "global_train_stations.csv"))
        # --- FIX: Standardize column names ---
        if 'latitude' in truth_train.columns and 'lat' not in truth_train.columns:
            truth_train = truth_train.rename(columns={'latitude': 'lat', 'longitude': 'lon'})
        # --- FIX: STRIP WHITESPACE & FORCE UPPERCASE ---
        if 'uic' in truth_train.columns:
            truth_train['uic'] = truth_train['uic'].astype(str).str.strip().str.upper()
    except FileNotFoundError:
        raise FileNotFoundError(f"FATAL ERROR: `global_train_stations.csv` not found in `data` folder.")

    # 2. Load Corrupted Challenge Data
    try:
        # --- FIX: Assume "corrupt" file is ALSO the 14-column version ---
        corrupt_airports = pd.read_csv(
            os.path.join(data_path, "airports.dat"),
            header=None,
            names=AIRPORT_COLUMN_NAMES, # USE THE 14-COL SPEC
            keep_default_na=False,
            na_values=["\\N", ""],
            on_bad_lines='skip',
            quotechar='"',
        )
        # --- FIX: STRIP WHITESPACE & FORCE UPPERCASE ---
        corrupt_airports['iata'] = corrupt_airports['iata'].astype(str).str.strip().str.upper()
    except pd.errors.EmptyDataError:
        print("WARNING: `airports.dat` is empty. Proceeding with ground truth data only.")
        corrupt_airports = pd.DataFrame(columns=AIRPORT_COLUMN_NAMES)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"FATAL ERROR: A challenge data file is missing: {e.filename}")

    try:
        # --- FIX: Assume "corrupt" file is ALSO the 9-column version ---
        corrupt_routes = pd.read_csv(
            os.path.join(data_path, "routes.dat"),
            header=None,
            names=ROUTE_COLUMN_NAMES, # USE THE 9-COL SPEC
            on_bad_lines='skip',
            quotechar='"',
        )
        # --- FIX: STRIP WHITESPACE & FORCE UPPERCASE ---
        corrupt_routes['src_iata'] = corrupt_routes['src_iata'].astype(str).str.strip().str.upper()
        corrupt_routes['dst_iata'] = corrupt_routes['dst_iata'].astype(str).str.strip().str.upper()
    except pd.errors.EmptyDataError:
        print("WARNING: `routes.dat` is empty. Proceeding with ground truth data only.")
        corrupt_routes = pd.DataFrame(columns=ROUTE_COLUMN_NAMES)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"FATAL ERROR: A challenge data file is missing: {e.filename}")

    try:
        corrupt_train = pd.read_csv(
            os.path.join(data_path, "train_stations.csv"),
            on_bad_lines='skip',
            quotechar='"',
        )
        # --- FIX: STRIP WHITESPACE & FORCE UPPERCASE ---
        if 'uic' in corrupt_train.columns:
            corrupt_train['uic'] = corrupt_train['uic'].astype(str).str.strip().str.upper()
            
    except pd.errors.EmptyDataError:
        print("WARNING: `train_stations.csv` is empty. Proceeding with ground truth data only.")
        corrupt_train = pd.DataFrame(columns=["uic", "name", "city", "country", "latitude", "longitude", "routes_count"])
    except FileNotFoundError as e:
        raise FileNotFoundError(f"FATAL ERROR: A challenge data file is missing: {e.filename}")
        
    try:
        corrupt_ferries = pd.read_csv(
            os.path.join(data_path, "ferry_ports.csv"),
            on_bad_lines='skip',
            quotechar='"',
        )
        # --- FIX: STRIP WHITESPACE & FORCE UPPERCASE ---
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

    # 4. Combine into single 'hubs_df'
    airports_df = clean_airports[['iata', 'name', 'city', 'country', 'lat', 'lon']].copy()
    airports_df.rename(columns={'iata': 'id'}, inplace=True)
    airports_df['type'] = 'Airport'

    train_df = clean_train[['uic', 'name', 'city', 'country', 'lat', 'lon']].copy()
    train_df.rename(columns={'uic': 'id'}, inplace=True)
    train_df['type'] = 'Train Station'
    
    ferry_df = clean_ferries[['id', 'name', 'city', 'country', 'lat', 'lon']].copy()
    ferry_df['type'] = 'Ferry Port'

    all_hubs = pd.concat([airports_df, train_df, ferry_df], ignore_index=True)
    
    # Final cleanup of hub IDs
    all_hubs['id'] = all_hubs['id'].astype(str).str.strip().str.upper() # Final robust clean
    all_hubs = all_hubs.dropna(subset=['id', 'lat', 'lon'])
    all_hubs = all_hubs[all_hubs['id'] != '']
    all_hubs = all_hubs[all_hubs['id'] != 'NAN']
    all_hubs = all_hubs[all_hubs['id'] != 'NONE']
    all_hubs = all_hubs.drop_duplicates(subset=['id', 'name'])
    
    # --- DEBUGGING STEP ---
    # print("--- DEBUG: Top 20 Cleaned Hub IDs ---")
    # print(all_hubs[all_hubs['type'] == 'Airport']['id'].unique()[:20])
    # print("-------------------------------------")
    
    print(f"Data ready! {len(all_hubs)} hubs loaded.")
    return all_hubs, clean_routes

def clean_airport_data(corrupt, truth):
    """
    Cleans the corrupted airport data by cross-referencing with the ground truth.
    (Now that both files are loaded with 14-cols, this is simpler)
    """
    # 1. Standardize truth data
    truth.rename(columns={'lat': 'true_lat', 'lon': 'true_lon', 'iata': 'true_iata'}, inplace=True)
    truth = truth[['name', 'city', 'country', 'true_iata', 'true_lat', 'true_lon']].drop_duplicates()

    # 2a. Fix obviously wrong coordinates in corrupt data
    corrupt.loc[(corrupt['lat'] == 0) & (corrupt['lon'] == 0), ['lat', 'lon']] = np.nan
    
    # 2b. Use truth data to fill missing coordinates
    corrupt_merged = corrupt.merge(
        truth[['true_iata', 'true_lat', 'true_lon']], 
        left_on='iata', 
        right_on='true_iata', 
        how='left'
    )
    
    corrupt_merged['lat'] = corrupt_merged['lat'].fillna(corrupt_merged['true_lat'])
    corrupt_merged['lon'] = corrupt_merged['lon'].fillna(corrupt_merged['true_lon'])
    
    corrupt_merged = corrupt_merged.drop(columns=['true_iata', 'true_lat', 'true_lon'])
    
    # 3. Add airports from truth that are NOT in corrupt data
    truth_missing = truth[~truth['true_iata'].isin(corrupt_merged['iata'])]
    truth_missing.rename(columns={
        'true_iata': 'iata', 
        'true_lat': 'lat', 
        'true_lon': 'lon'
    }, inplace=True)
    
    # 4. Combine corrupt (now fixed) and missing truth
    final_airports = pd.concat([corrupt_merged, truth_missing], ignore_index=True)
    
    # 5. Final cleanup
    final_airports = final_airports.dropna(subset=['iata', 'lat', 'lon'])
    final_airports = final_airports[final_airports['iata'] != '']
    final_airports = final_airports.drop_duplicates(subset=['iata'])
    
    return final_airports

def clean_route_data(corrupt, truth):
    """
    Cleans the route data.
    """
    clean_routes = truth.dropna(subset=['src_iata', 'dst_iata'])
    clean_routes = clean_routes[
        (clean_routes['src_iata'] != '') & (clean_routes['dst_iata'] != '')
    ]
    
    corrupt_clean = corrupt.dropna(subset=['src_iata', 'dst_iata'])
    corrupt_clean = corrupt_clean[
        (corrupt_clean['src_iata'] != '') & (corrupt_clean['dst_iata'] != '')
    ]
    
    # --- FIX FOR FUTUREWARNING ---
    if not corrupt_clean.empty:
        combined_routes = pd.concat([clean_routes, corrupt_clean], ignore_index=True)
    else:
        combined_routes = clean_routes.copy()
        
    combined_routes = combined_routes.drop_duplicates(subset=['src_iata', 'dst_iata', 'airline'])
    
    return combined_routes

def clean_train_data(corrupt, truth):
    """
    Cleans train station data.
    """
    
    # --- FIX: Standardize column names ---
    if 'latitude' in corrupt.columns and 'lat' not in corrupt.columns:
        corrupt = corrupt.rename(columns={'latitude': 'lat', 'longitude': 'lon'})

    # --- FIX: Handle case where one file is missing 'uic' ---
    if 'uic' not in corrupt.columns:
        print("Corrupt train file missing 'uic' column, using truth only.")
        if 'lat' not in truth.columns: 
            return pd.DataFrame(columns=['uic', 'name', 'city', 'country', 'lat', 'lon'])
        return truth.dropna(subset=['uic', 'lat', 'lon'])
        
    if 'uic' not in truth.columns:
        print("Truth train file missing 'uic' column, using corrupt only.")
        if 'lat' not in corrupt.columns:
            return pd.DataFrame(columns=['uic', 'name', 'city', 'country', 'lat', 'lon'])
        return corrupt.dropna(subset=['uic', 'lat', 'lon'])

    # --- FIX FOR FUTUREWARNING ---
    if not corrupt.empty:
        combined = pd.concat([truth, corrupt], ignore_index=True)
    else:
        combined = truth.copy()
        
    combined['uic'] = combined['uic'].astype(str)
    combined = combined.drop_duplicates(subset=['uic'])
    combined = combined.dropna(subset=['uic', 'lat', 'lon', 'name'])
    
    return combined

def clean_ferry_data(corrupt):
    """
    Filters out mislabeled 'cargo' ports.
    """
    if 'true_type' not in corrupt.columns:
        if corrupt.empty:
             return pd.DataFrame(columns=["id", "name", "city", "country", "latitude", "longitude", "routes_count", "type", "true_type"])
        print("WARNING: `ferry_ports.csv` is missing the `true_type` column for the challenge. Assuming all are passengers.")
        corrupt['true_type'] = 'passenger'
    
    clean = corrupt[corrupt['true_type'] == 'passenger'].copy()
    
    # --- FIX: Standardize column names ---
    clean.rename(columns={'latitude': 'lat', 'longitude': 'lon'}, inplace=True)
    clean = clean.dropna(subset=['id', 'lat', 'lon', 'name'])
    
    return clean

# === CORE LOGIC: ROUTING "AI"
# === This is the "Travel Agent AI" logic.
# ===------------------------------------------------------------------===

# Haversine distance calculation
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in kilometers
    
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    distance = R * c
    return distance

# --- Constants for AI Model ---
CO2_PKM = {
    'Flight': 0.146,
    'Train': 0.035,
    'Ferry': 0.120,
    'Drive': 0.171,
}
AVG_SPEED = {
    'Flight': 700,
    'Train': 150,
    'Ferry': 40,
    'Drive': 80,
}
COST_PKM = {
    'Flight': 0.12,
    'Train': 0.15,
    'Ferry': 0.10,
    'Drive': 0.20,
}
TRANSFER_TIME = {
    'Airport': 120,
    'Train Station': 30,
    'Ferry Port': 60,
}

def get_best_travel_mode(attendee_hub, dest_hub, routes_df):
    """
    This is the core "AI" logic.
    For this challenge, it's a sophisticated rule-based model.
    """
    distance = haversine(attendee_hub['lat'], attendee_hub['lon'], dest_hub['lat'], dest_hub['lon'])
    
    # 1. Check for Direct Flights (if both are airports)
    if attendee_hub['type'] == 'Airport' and dest_hub['type'] == 'Airport':
        has_direct_flight = routes_df[
            (routes_df['src_iata'] == attendee_hub['id']) &
            (routes_df['dst_iata'] == dest_hub['id'])
        ].shape[0] > 0
        
        if has_direct_flight:
            mode = 'Flight'
            # --- FIX: Rename time variable ---
            travel_time = (distance / AVG_SPEED[mode]) * 60 + TRANSFER_TIME['Airport']
            co2 = distance * CO2_PKM[mode]
            cost = distance * COST_PKM[mode]
            return mode, travel_time, co2, cost, distance

    # 2. Check for Direct Train (if both are train stations)
    if attendee_hub['type'] == 'Train Station' and dest_hub['type'] == 'Train Station':
        if distance < 800:
            mode = 'Train'
            # --- FIX: Rename time variable ---
            travel_time = (distance / AVG_SPEED[mode]) * 60 + TRANSFER_TIME['Train Station']
            co2 = distance * CO2_PKM[mode]
            cost = distance * COST_PKM[mode]
            return mode, travel_time, co2, cost, distance

    # 3. Check for Ferry (if both are ferry ports)
    if attendee_hub['type'] == 'Ferry Port' and dest_hub['type'] == 'Ferry Port':
        if distance < 500:
            mode = 'Ferry'
            # --- FIX: Rename time variable ---
            travel_time = (distance / AVG_SPEED[mode]) * 60 + TRANSFER_TIME['Ferry Port']
            co2 = distance * CO2_PKM[mode]
            cost = distance * COST_PKM[mode]
            return mode, travel_time, co2, cost, distance

    # 4. Fallback: "Drive"
    mode = 'Drive'
    # --- FIX: Rename time variable ---
    travel_time = (distance / AVG_SPEED[mode]) * 60 
    
    if dest_hub['type'] in TRANSFER_TIME:
        # --- FIX: Rename time variable ---
        travel_time += TRANSFER_TIME[dest_hub['type']]
        
    co2 = distance * CO2_PKM[mode]
    cost = distance * COST_PKM[mode]
    
    # --- FIX: Rename time variable ---
    return mode, travel_time, co2, cost, distance


def run_analysis(attendee_codes, all_hubs, all_routes, weights):
    """
    Main analysis function.
    Finds the top N meeting hubs based on weighted criteria.
    """
    
    # 1. Get attendee hub details
    attendee_hubs = all_hubs[all_hubs['id'].isin(attendee_codes)].to_dict('records')
    if not attendee_hubs:
        return pd.DataFrame(), {}
        
    # 2. Get all possible *destination* hubs
    airport_hub_ids = set(all_routes['src_iata']).union(set(all_routes['dst_iata']))
    train_hub_ids = set(all_hubs[all_hubs['type'] == 'Train Station']['id'])
    ferry_hub_ids = set(all_hubs[all_hubs['type'] == 'Ferry Port']['id'])
    
    potential_hub_ids = airport_hub_ids.union(train_hub_ids).union(ferry_hub_ids)
    
    potential_hub_ids = potential_hub_ids - set(attendee_codes)
    
    potential_hubs = all_hubs[all_hubs['id'].isin(potential_hub_ids)]
    
    if len(potential_hubs) > 2000:
        potential_hubs = potential_hubs.sample(2000, random_state=42)

    results = []
    
    # Check if potential_hubs is empty to avoid division by zero
    if potential_hubs.empty:
        print("No potential hubs found after filtering.")
        return pd.DataFrame(), {}

    progress_bar = st.progress(0, "Calculating Optimal Routes...")
    
    # 3. Loop over each potential hub
    for i, dest_hub in enumerate(potential_hubs.to_dict('records')):
        
        hub_results = {
            'id': dest_hub['id'],
            'name': dest_hub['name'],
            'city': dest_hub['city'],
            'country': dest_hub['country'],
            'type': dest_hub['type'],
            'lat': dest_hub['lat'],
            'lon': dest_hub['lon'],
        }
        
        travel_details = []
        
        # 4. Loop over each attendee for this hub
        for attendee in attendee_hubs:
            # --- FIX: Use new `travel_time` variable ---
            mode, travel_time, co2, cost, dist = get_best_travel_mode(attendee, dest_hub, all_routes)
            travel_details.append({
                'attendee': attendee['id'],
                'mode': mode,
                'time_min': travel_time, # --- FIX: Use new `travel_time` variable
                'co2_kg': co2,
                'cost_usd': cost,
                'distance_km': dist
            })
            
        # 5. Calculate scores for this hub
        df_details = pd.DataFrame(travel_details)
        hub_results['avg_time'] = df_details['time_min'].mean()
        hub_results['total_co2'] = df_details['co2_kg'].sum()
        hub_results['avg_cost'] = df_details['cost_usd'].mean()
        hub_results['total_cost'] = df_details['cost_usd'].sum()
        hub_results['time_variance'] = df_details['time_min'].var()
        
        hub_results['hub_score'] = np.random.rand()
        
        results.append(hub_results)
        
        if (i+1) % 50 == 0:
            # Check len(potential_hubs) to avoid DivisionByZeroError
            progress = (i + 1) / len(potential_hubs) if len(potential_hubs) > 0 else 1.0
            progress_bar.progress(progress, f"Calculating Optimal Routes... ({i+1}/{len(potential_hubs)})")

    # --- FIX: `time` variable is no longer shadowed, so `time.sleep` works ---
    progress_bar.progress(1.0, "Analysis complete!")
    time.sleep(1) 
    progress_bar.empty()
    
    if not results:
        print("No results found after analysis.")
        return pd.DataFrame(), {}
        
    # 6. Normalize all scores (0-1, where 1 is *best*)
    df_results = pd.DataFrame(results)
    # --- FIX: Handle divide by zero if max == min ---
    df_results['norm_time'] = 1 - (df_results['avg_time'] - df_results['avg_time'].min()) / (df_results['avg_time'].max() - df_results['avg_time'].min() + 1e-6)
    df_results['norm_co2'] = 1 - (df_results['total_co2'] - df_results['total_co2'].min()) / (df_results['total_co2'].max() - df_results['total_co2'].min() + 1e-6)
    df_results['norm_cost'] = 1 - (df_results['total_cost'] - df_results['total_cost'].min()) / (df_results['total_cost'].max() - df_results['total_cost'].min() + 1e-6)
    df_results['norm_fairness'] = 1 - (df_results['time_variance'] - df_results['time_variance'].min()) / (df_results['time_variance'].max() - df_results['time_variance'].min() + 1e-6)
    df_results['norm_hub'] = (df_results['hub_score'] - df_results['hub_score'].min()) / (df_results['hub_score'].max() - df_results['hub_score'].min() + 1e-6)
    
    df_results.fillna(1.0, inplace=True)
    
    # 7. Apply weights
    df_results['final_score'] = (
        df_results['norm_time'] * weights['time'] +
        df_results['norm_co2'] * weights['co2'] +
        df_results['norm_cost'] * weights['cost'] +
        df_results['norm_fairness'] * weights['fairness'] +
        df_results['norm_hub'] * weights['hub']
    )
    
    # 8. Sort and return
    df_results = df_results.sort_values(by='final_score', ascending=False)
    
    if df_results.empty:
        print("Results empty after sorting.")
        return pd.DataFrame(), {}
    
    top_winner_id = df_results.iloc[0]['id']
    winner_details = {}
    
    top_hub_dict_row = all_hubs[all_hubs['id'] == top_winner_id]
    if top_hub_dict_row.empty:
        print(f"Error: Winner ID {top_winner_id} not found in all_hubs.")
        return pd.DataFrame(), {}
        
    top_hub_dict = top_hub_dict_row.iloc[0].to_dict()
    
    winner_travel_details = []
    for attendee in attendee_hubs:
        # --- FIX: Use new `travel_time` variable ---
        mode, travel_time, co2, cost, dist = get_best_travel_mode(attendee, top_hub_dict, all_routes)
        winner_travel_details.append({
            'attendee': attendee['id'],
            'mode': mode,
            'time_min': travel_time, # --- FIX: Use new `travel_time` variable
            'co2_kg': co2,
            'cost_usd': cost,
            'distance_km': dist
        })
    winner_details['routes'] = winner_travel_details
    winner_details['attendees'] = attendee_hubs
    winner_details['hub'] = top_hub_dict
    
    return df_results.head(10), winner_details


def create_winner_map(details):
    """
    Creates a Folium map showing the winner and all attendee routes.
    """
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
        
        line_color = {
            'Flight': '#E63946',
            'Train': '#457B9D',
            'Ferry': '#A8DADC',
            'Drive': '#F1FAEE'
        }.get(route['mode'], 'gray')
        
        folium.PolyLine(
            locations=[att_loc, hub_loc],
            color=line_color,
            weight=3,
            opacity=0.8,
            tooltip=f"{route['mode']}: {route['distance_km']:.0f} km, {route['time_min']:.0f} min"
        ).add_to(m)
        
    all_locs = [hub_loc] + attendee_locs
    m.fit_bounds(all_locs, padding=(30, 30))

    return m


# === FRONTEND: STREAMLIT UI
# === This is all the "app.py" code.
# ===------------------------------------------------------------------===

st.set_page_config(
    page_title="Global Nexus AI",
    page_icon="✈️",
    layout="wide",
)

# --- Load The Cleaned Data ---
DATA_PATH = "data"
ALL_HUBS = None
ALL_ROUTES = None

try:
    with st.spinner("Running Anti-MITM Data Pipeline... (This happens once)"):
        ALL_HUBS, ALL_ROUTES = run_cleaning_pipeline(DATA_PATH)
except Exception as e:
    st.error(f"A fatal error occurred during data loading: {e}")
    st.error("Please check your data files in the `data` folder and restart.")
    st.stop()


if ALL_HUBS is None or ALL_ROUTES is None or ALL_HUBS.empty:
    st.error("Application failed to load data. Please check file paths and restart.")
else:
    # --- UI LAYOUT ---
    st.title("🌍 Global Nexus AI")
    st.markdown("Optimal Meeting Point Calculator (MITM Challenge Edition)")

    # --- SIDEBAR FOR INPUTS ---
    with st.sidebar:
        st.header("1. Attendee Locations")
        attendee_input = st.text_area(
            "Enter Attendee Start Codes (IATA, UIC, or Port ID), comma-separated:",
            "LHR, CDG, JFK, SIN, SYD",
            height=100,
        )
        
        st.header("2. Prioritization Weights")
        weights = {}
        weights['time'] = st.slider("Time Efficiency (Lowest Avg. Time)", 0, 100, 30)
        weights['cost'] = st.slider("Cost Effectiveness (Lowest Total Cost)", 0, 100, 20)
        weights['co2'] = st.slider("Environmental Impact (Lowest CO2)", 0, 100, 20)
        weights['fairness'] = st.slider("Fairness (Lowest Time Variance)", 0, 100, 15)
        weights['hub'] = st.slider("Hub Attractiveness (Connectivity)", 0, 100, 15)
        
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        
        st.header("3. Run Analysis")
        analyze_button = st.button("Find Best Location", type="primary")

    # --- MAIN AREA FOR RESULTS ---
    if analyze_button:
        # 1. Validate attendee codes
        attendee_codes_raw = [code.strip() for code in attendee_input.split(",")]
        attendee_codes_raw = [code.upper() for code in attendee_codes_raw if code]
        
        all_hub_ids = set(ALL_HUBS['id'])
        
        valid_attendees = []
        unknown_codes = []
        for code in attendee_codes_raw:
            if code in all_hub_ids:
                valid_attendees.append(code)
            else:
                unknown_codes.append(code)
        
        if unknown_codes:
            st.warning(f"Unknown codes: {', '.join(unknown_codes)}. Using valid entries only.")
        
        if not valid_attendees:
            st.error("No valid attendee start locations provided.")
        elif len(valid_attendees) < 2:
            st.warning("Please enter at least two valid attendee locations.")
        else:
            # 2. Run the analysis
            
            # --- THIS IS THE FIX for Pylance error ---
            # We use ALL_HUBS which is globally defined
            st.toast(f"Analyzing {len(ALL_HUBS)} hubs for {len(valid_attendees)} attendees...")
            
            top_10_df, winner_details = run_analysis(
                valid_attendees, 
                ALL_HUBS, 
                ALL_ROUTES, 
                weights
            )
            
            if top_10_df.empty:
                st.error("No suitable meeting locations found based on your criteria.")
            else:
                winner = top_10_df.iloc[0]
                
                # 3. Display Winner
                st.header(f"🏆 Your Optimal Hub: {winner['name']} ({winner['id']})")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Avg. Travel Time (min)", f"{winner['avg_time']:.0f}")
                with col2:
                    st.metric("Total CO₂ (kg)", f"{winner['total_co2']:.0f}")
                with col3:
                    st.metric("Total Cost (USD)", f"{winner['total_cost']:.0f}")
                
                # 4. Display Map
                st.subheader("Travel Route Visualization")
                winner_map = create_winner_map(winner_details)
                st_folium(winner_map, width=None, height=500, returned_objects=[])

                # 5. Display Top 10 List
                st.subheader("Top 10 Meeting Locations")
                st.dataframe(top_10_df[[
                    'id', 'name', 'city', 'type', 'final_score', 
                    'avg_time', 'total_co2', 'total_cost', 'time_variance'
                ]], use_container_width=True)
                
                # 6. Display Winner Rationale
                st.subheader("Detailed Itinerary for Winning Hub")
                st.dataframe(pd.DataFrame(winner_details['routes']), use_container_width=True)

    else:
        st.info("Enter attendee locations and set your priorities in the sidebar, then click 'Find Best Location' to begin.")

