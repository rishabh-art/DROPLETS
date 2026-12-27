import requests

#KEY variables
WRITE_API_KEY = '1WZMKBFL00RHXVOO'
CHANNEL_ID = '2731734'

# The data sending part
data = {
    'api_key': WRITE_API_KEY,
    'field1': 0,  # field 1 is the current classified class. 1 for Flush, 2 for tap, 3 for shower and 0 for background audio(below threshold)
    'field2': 0   # Example data
}

# Hit the thingspeak server!
url = f'https://api.thingspeak.com/update'

# Launch the data!
response = requests.post(url, data=data)

# Check if launch did not blast midway(it didn't)
if response.status_code == 200:
    print("Data sent successfully!")
else:
    print(f"Failed to send data: {response.status_code} - {response.text}")