import threading
from demo_config import get_required_env
import requests
import os
from datetime import datetime
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


class ImageHandler(FileSystemEventHandler):
    def __init__(self, upload_url):
        self.upload_url = upload_url

    def on_created(self, event):
        if event.is_directory:
            return
        if event.src_path.endswith('.png'):
            thread = threading.Thread(target=self.upload_image, args=(event.src_path,))
            thread.start()

    def upload_image(self, file_path):
        with open(file_path, "rb") as file:
            headers = {
                "Authorization": get_required_env("FENCE_API_TOKEN")
            }
            files = {
                "file": (file_path, file, "application/octet-stream")
            }
            response = requests.post(self.upload_url, headers=headers, files=files)
            # For Logs Only
            print(f"Upload response for {file_path}: {response.status_code}")


def monitor_folder(folder_path, upload_url):
    event_handler = ImageHandler(upload_url)
    observer = Observer()
    observer.schedule(event_handler, folder_path, recursive=False)
    observer.start()
    try:
        while True:
            pass
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == '__main__':
    output_folder = "./output/"
    upload_url = get_required_env("FENCE_UPLOAD_URL")
    print("Waiting for new images to upload ...")

    monitor_folder(output_folder, upload_url)