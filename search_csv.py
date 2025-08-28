import pandas as pd
import requests
from bs4 import BeautifulSoup

# Load the CSV file
df = pd.read_csv('filtered_rows.csv', nrows=10000)

# Extract columns
app_names = df.iloc[:, 0]  # Column 2: App name
urls = df.iloc[:, 19]      # Column 20: URLs

def fetch_document_by_app_name(app_name):
    try:
        
        # Find the row index for the given app name
        row_index = app_names[app_names == app_name].index
        if len(row_index) == 0:
            print("App name not found. Please enter a valid app name.")
            return

        # Get the URL for the app name
        url = urls.iloc[row_index[0]]
        response = requests.get(url)
        response.raise_for_status()

        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove script and style elements
        for script_or_style in soup(['script', 'style']):
            script_or_style.decompose()

        # Extract visible text
        text = soup.get_text(separator='\n')
        lines = [line.strip() for line in text.splitlines()]
        visible_text = '\n'.join(line for line in lines if line)

        # Save the visible text to a file
        output_filename = f"{app_name}_output.txt"
        with open(output_filename, "w", encoding="utf-8") as file:
            file.write(visible_text)

        print(f"Visible text for app '{app_name}' has been saved to '{output_filename}'.")

    except requests.exceptions.RequestException as e:
        print(f"Error fetching document: {e}")

app_name_input = input("Enter the app name: ")
fetch_document_by_app_name(app_name_input)