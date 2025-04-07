import requests

# Replace this with your JWT access token
access_token = "t7OJpwEJE5M8EoQzGAlgPsWPj1oiQgp3"

# The shared link URL from Box (replace with your actual link)
shared_link = "https://cmu.box.com/s/glmxf2qjjs4ofig1m9ip4fp1tgur0d6r"

# Box API endpoint for shared links
url = f"https://api.box.com/2.0/shared_items/{shared_link.split('/')[-1]}"

# Set the headers with the access token
headers = {
    "Authorization": f"Bearer {access_token}"
}

# Send the request to get the shared file information
response = requests.get(url, headers=headers)

# Check if the request was successful
if response.status_code == 200:
    file_info = response.json()
    file_id = file_info['id']  # Extract the file ID

    # Now that we have the file ID, we can get the content
    file_url = f"https://api.box.com/2.0/files/{file_id}/content"

    # Send the request to download the file
    file_response = requests.get(file_url, headers=headers)

    # Check if the file download was successful
    if file_response.status_code == 200:
        # Save the file to your local directory
        with open("downloaded_file.zip", "wb") as file:
            file.write(file_response.content)
        print("File downloaded successfully!")
    else:
        print(f"Failed to download the file: {file_response.status_code}")
else:
    print(f"Failed to access shared link: {response.status_code}")