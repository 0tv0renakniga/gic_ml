import pandas as pd
from pathlib import Path

# Configuration
base_path = Path("data/interim/swarm")
satellites = ["A", "B", "C"]
# Ensure column names and dtypes match your specifications
dtypes = {
    'satellite': 'object',
    'latitude_deg': 'float64',
    'longitude_deg': 'float64',
    'radius_m': 'float64',
    'f_nT': 'float64',
    'flags_f': 'uint8',
    'flags_b': 'uint8',
    'b_north_nT': 'float64',
    'b_east_nT': 'float64',
    'b_center_nT': 'float64',
    'source_collection': 'object'
}

all_dataframes = []

for sat in satellites:
    print(f"--- Quality Report for Satellite {sat} ---")
    
    # Path to the satellite's monthly directory
    sat_path = base_path / sat / "2016" / "06"
    files = sorted(list(sat_path.glob("*.parquet")))
    
    for file in files:
        # Load the file
        df = pd.read_parquet(file)
        
        # 1. Quality Checks
        missing_f_frac = df['f_nT'].isna().mean()
        unique_flags_f = df['flags_f'].unique()
        unique_flags_b = df['flags_b'].unique()
        
        print(f"File: {file.name}")
        print(f"  Missing f_nT: {missing_f_frac:.2%}")
        print(f"  Unique flags_f: {unique_flags_f}")
        print(f"  Unique flags_b: {unique_flags_b}")
        
        # 2. Add to list for concatenation
        all_dataframes.append(df)

# 3. Concatenate everything into one master DataFrame
master_df = pd.concat(all_dataframes, ignore_index=True)

# Ensure correct dtypes after concatenation
master_df = master_df.astype(dtypes)

print("\n--- Final Concatenation Summary ---")
print(f"Total rows: {len(master_df)}")
print(master_df.info())
