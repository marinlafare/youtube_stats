import os
import googleapiclient.discovery
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.colors as mcolors

import re
import googleapiclient.discovery
import googleapiclient.errors

from dotenv import load_dotenv
from pathlib import Path

# --- env stuff ---
current_script_dir = Path(__file__).resolve().parent
env_file_name = '.env'
env_file_absolute_path = current_script_dir / env_file_name
load_dotenv(env_file_absolute_path, override=True)


API_KEY = os.getenv("API_KEY")

def get_channel_data(CHANNEL_ID, joblib_name:str):
    data = get_channel_videos_df(CHANNEL_ID)
    joblib.dump(data,f'sources/{joblib_name}.pkl')
    return data
def get_since_year_segment(since_year, data):
    data = data.copy()
    data['upload_date'] = data['upload_date'].dt.tz_localize(None)
    year_rim = f'{since_year - 1}-12-31'
    filtered_data = data[data.upload_date > pd.to_datetime(year_rim)]
    return filtered_data

def get_year_segment(year, data):
    data = data.copy()
    data['upload_date'] = data['upload_date'].dt.tz_localize(None)
    if pd.api.types.is_datetime64tz_dtype(data['upload_date']):
        data['upload_date'] = data['upload_date'].dt.tz_localize(None)

    # Define the start and end dates for the specific year
    start_date = pd.to_datetime(f'{year}-01-01')
    end_date = pd.to_datetime(f'{year}-12-31')

    # Filter the DataFrame to include only rows within the specified year
    filtered_data = data[(data.upload_date >= start_date) & (data.upload_date <= end_date)]

    return filtered_data

def get_channel_videos_df(channel_id, API_KEY:str=API_KEY):
    """
    Fetches video names, upload dates, and view counts for a channel, excluding videos 180 seconds or shorter, 
    and returns a pandas DataFrame.

    Args:
        api_key (str): Your YouTube Data API key.
        channel_id (str): The ID of the YouTube channel.

    Returns:
        pd.DataFrame: A DataFrame with columns 'video_name', 'upload_date', and 'number_of_views'.
                      Returns an empty DataFrame if no data is found or an error occurs.
    """
    youtube = googleapiclient.discovery.build("youtube", "v3", developerKey=API_KEY)
    all_video_ids = []
    
    # 1. Get the channel's uploads playlist ID
    try:
        channel_request = youtube.channels().list(
            part="contentDetails",
            id=channel_id
        )
        channel_response = channel_request.execute()
        uploads_playlist_id = channel_response['items'][0]['contentDetails']['relatedPlaylists']['uploads']
    except (IndexError, KeyError, googleapiclient.errors.HttpError) as e:
        print(f"Error: Could not get uploads playlist ID. Check if channel ID is correct. {e}")
        return pd.DataFrame()

    # 2. Get all video IDs from the uploads playlist (with pagination)
    next_page_token = None
    while True:
        try:
            playlist_request = youtube.playlistItems().list(
                part="contentDetails",
                playlistId=uploads_playlist_id,
                maxResults=50,
                pageToken=next_page_token
            )
            playlist_response = playlist_request.execute()
            
            for item in playlist_response['items']:
                all_video_ids.append(item['contentDetails']['videoId'])
            
            next_page_token = playlist_response.get('nextPageToken')
            if not next_page_token:
                break
        except googleapiclient.errors.HttpError as e:
            print(f"An HTTP error occurred while fetching playlist items: {e}")
            return pd.DataFrame()
            
    if not all_video_ids:
        print("Error: No videos found in the uploads playlist.")
        return pd.DataFrame()
    
    # Helper function to parse ISO 8601 duration string into seconds
    def parse_duration_to_seconds(duration_str):
        if not duration_str.startswith('PT'):
            return 0
        
        duration_str = duration_str[2:]
        seconds = 0
        match_h = re.search(r'(\d+)H', duration_str)
        if match_h:
            seconds += int(match_h.group(1)) * 3600
        match_m = re.search(r'(\d+)M', duration_str)
        if match_m:
            seconds += int(match_m.group(1)) * 60
        match_s = re.search(r'(\d+)S', duration_str)
        if match_s:
            seconds += int(match_s.group(1))
        return seconds
    
    # 3. Get video details (title, published date, view count) in batches of 50
    video_details = []
    for i in range(0, len(all_video_ids), 50):
        batch_of_ids = all_video_ids[i:i + 50]
        try:
            video_request = youtube.videos().list(
                part="snippet,statistics,contentDetails",
                id=','.join(batch_of_ids)
            )
            video_response = video_request.execute()
            
            for item in video_response['items']:
                duration_str = item['contentDetails'].get('duration', 'PT0S')
                duration_seconds = parse_duration_to_seconds(duration_str)
                
                if duration_seconds > 180:
                    title = item['snippet']['title']
                    upload_date = item['snippet']['publishedAt']
                    view_count = item['statistics'].get('viewCount', 0)
                    
                    video_details.append({
                        "video_name": title,
                        "upload_date": upload_date,
                        "number_of_views": view_count
                    })
        except Exception as e:
            print(f"An error occurred while fetching video details: {e}")
            continue

    # Create the DataFrame from the collected list of dictionaries
    df = pd.DataFrame(video_details)
    
    # Clean up the data types
    if not df.empty:
        df['upload_date'] = pd.to_datetime(df['upload_date'])
        df['number_of_views'] = pd.to_numeric(df['number_of_views'])
    
    return df

def plot_multi_channel_yearly_averages(channels_data_dict, limit=None):
    """
    Plots the yearly average views for multiple YouTube channels on a single graph.

    Args:
        channels_data_dict (dict): A dictionary where keys are channel names (str)
                                   and values are pandas DataFrames with 'upload_date'
                                   (datetime) and 'number_of_views' (numeric) columns.
        limit (int, optional): The upper limit for the y-axis. Defaults to None,
                               in which case the limit is determined automatically.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Loop through each channel and its DataFrame
    for channel_name, df in channels_data_dict.items():
        if df.empty:
            print(f"Warning: DataFrame for '{channel_name}' is empty. Skipping.")
            continue
            
        # Group data by year and calculate the mean views
        yearly_averages = df.groupby(df['upload_date'].dt.year)['number_of_views'].mean().reset_index()
        
        # Plot the yearly averages for the current channel
        ax.plot(yearly_averages['upload_date'], yearly_averages['number_of_views'], 
                marker='o', linestyle='-', label=channel_name)

    # Set the y-axis limit if a value is provided
    if limit is not None:
        ax.set_ylim(0, limit)
        
    # Set the plot title and labels
    ax.set_title('Yearly Average Views of Multiple YouTube Channels')
    ax.set_xlabel('Year')
    ax.set_ylabel('Average Number of Views')
    
    # Format the y-axis to show whole numbers with commas
    ax.get_yaxis().set_major_formatter(
        ticker.FuncFormatter(lambda x, p: f'{int(x):,}')
    )

    # Set x-axis ticks to show only the years, assuming they are integers
    # This requires a non-empty DataFrame, so we check first
    if 'yearly_averages' in locals() and not yearly_averages.empty:
      ax.set_xticks(yearly_averages['upload_date'].unique())
    
    # Add a legend and a grid
    ax.legend(title='Channel')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    # Adjust layout
    plt.tight_layout()
    plt.show()

def plot_with_year_means(data, limit=None):
    """
    Plots video views over time with horizontal lines for the mean views of each year.
    
    Args:
        data (pd.DataFrame): A DataFrame with 'upload_date' (datetime) and 
                             'number_of_views' (numeric) columns.
        limit (int, optional): The upper limit for the y-axis. Defaults to None.
    """
    # Create a copy to avoid modifying the original DataFrame
    data = data.copy()
    
    # Sort data by date and add a year column
    data.sort_values(by='upload_date', inplace=True)
    data['upload_year'] = data['upload_date'].dt.year
    
    # Get unique years and create a colormap
    unique_years = data['upload_year'].unique()
    colors = plt.cm.get_cmap('tab10', len(unique_years))

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot the data using the year for the x-axis
    ax.plot(data['upload_year'], data['number_of_views'], marker='o', label='Video Views')

    # Loop through years to plot the mean lines
    for i, year in enumerate(unique_years):
        year_data = data[data['upload_year'] == year]
        mean_views = year_data['number_of_views'].mean()
        ax.axhline(y=mean_views, color=colors(i), linestyle='--', linewidth=2, 
                   label=f'Mean Views {year}: {mean_views:,.0f}')
                   
    # Set the y-axis limit if a value is provided
    if limit is not None:
        ax.set_ylim(0, limit)
    
    # Set x-axis ticks to show only the years
    ax.set_xticks(unique_years)
    
    # Format the y-axis
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    
    # Set labels and title
    ax.set_title('Video Views by Upload Year with Yearly Means')
    ax.set_xlabel('Upload Year')
    ax.set_ylabel('Number of Views')
    
    # Add a legend
    ax.legend()
    
    # Adjust layout
    plt.tight_layout()

    plt.show()