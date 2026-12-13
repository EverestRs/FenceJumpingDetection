# import requests

# # Define the URL of the upload API

# # List of PNG image file paths to upload
# # image_files = ["image1.png", "image2.png", "image3.png"]
# # image_files = ["./output/snapshot_2024-12-17_14-22-57.png",
# #                "./output/snapshot_2024-12-17_14-22-58.png",
# #                "./output/snapshot_2024-12-17_14-22-59.png"]
# image_files = ["./output/snapshot_2025-01-02_15-24-51.png"]

# # Create a list of file tuples for the request
# files = [("files", (open(image, "rb"))) for image in image_files]

# # Send the POST request to upload the images
# response = requests.post(url, files=files)

# # Check the response status
# if response.status_code == 200:
#     print("Images uploaded successfully")
# else:
#     print(f"Failed to upload images. Status code: {response.status_code}")
#     print(response.text)

import requests
from demo_config import get_required_env

# Step 1: User login and get access token
# }

# Step 2: Use access token to upload image
upload_url = get_required_env("FENCE_UPLOAD_URL")
file_path = "./output/snapshot_2025-01-02_15-24-51.png"

with open(file_path, "rb") as file:
    headers = {
        "Authorization": get_required_env("FENCE_API_TOKEN")
    }
    files = {
        "file": (file_path, file, "application/octet-stream")
    }
    response = requests.post(upload_url, headers=headers, files=files)

print(response.status_code)
print(response.json())


# from ftplib import FTP
# from pathlib import Path
# import time

# def ftp_upload():
#     path = Path('./output')
#     # print("start thread")
#     ftp = FTP()
#     ftp.set_debuglevel(3)
#     ftp.encoding = "utf-8"
#     # 登录FTP服务器
#     print(ftp.getwelcome())
#     ftp.set_pasv(False)
#     ftp.cwd('/campus-api/api/common/upload')
#     while True:
#         files = [file.name for file in path.rglob("*.png")]
#         for file in files:
#             print(file)
#             with open("./{}".format(file), 'rb') as f:
#                 upload_order = "STOR " + file
#                 ftp.storbinary(upload_order, f)
#         ftp.quit()
#         time.sleep(5)


# if __name__ == '__main__':
#     ftp_upload()