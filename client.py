import requests
import os

# URL of the Flask app endpoint
url = "http://127.0.0.1:8001/upload_images"

# Path to the image you want to send
image_path = "test_image.jpg"

# Optional: Provide the height of the person in the image in cm
# If not provided, a default height will be used.
user_height_cm = 175  # Example height, change it to the actual height if you know it

# Check if the image file exists
if not os.path.exists(image_path):
    print(f"Error: Image file not found at '{image_path}'")
    print("Please make sure you have a test image named 'test_image.jpg' in the same directory.")
else:
    # Prepare the files and data for the POST request
    files = {
        'front': (os.path.basename(image_path), open(image_path, 'rb'), 'image/jpeg')
    }
    data = {
        'height_cm': user_height_cm
    }

    try:
        # Send the POST request
        print(f"Sending request to {url} with image: {image_path}")
        response = requests.post(url, files=files, data=data)

        # Check the response from the server
        if response.status_code == 200:
            print("\n✅ Request successful!")
            # Print the JSON response from the server
            print("Measurements:")
            print(response.json())
        else:
            print(f"\n❌ Error: Received status code {response.status_code}")
            print("Response:")
            print(response.text)

    except requests.exceptions.RequestException as e:
        print(f"\n❌ An error occurred while sending the request: {e}")

