# from glob import iglob
# import shutil
# import os
# import urllib.request
# import tarfile

# url_lst = ['https://cmu.box.com/shared/static/aynuwosa6wsm5f2fvrrtughw7xpdpr0t.tar',
#             'https://cmu.box.com/shared/static/1w8brbboxnj4pjsjfrmc3yrb3arfrvww.tar',
#             'https://cmu.box.com/shared/static/84ss5nvy5tl2iz7j991m3b2a6e15xrve.tar',
#             'https://cmu.box.com/shared/static/cx4ku9tzw8t0rjci5cvhva5mrsyuglph.tar']


# root_path = './ready_data/'
# for file_id in range(len(url_lst)):
#     print('Downloading {} of {}...'.format(file_id+1, len(url_lst)))
#     filename = os.path.join(root_path, 'temp{}.tar'.format(file_id))
#     urllib.request.urlretrieve(url_lst[file_id], filename)
#     print('Finished downloading to ' + filename)

#     # Downloaded file will be an archive file. Need to unpack it
#     # first.
#     print('Unpacking archive...')
#     tar_temp = tarfile.open(filename)
#     tar_temp.extractall(root_path)
#     tar_temp.close()
#     print('Finished unpacking.')

#     # After finishing with unpacking, will delete the archive file.
#     os.remove(filename)

# # Download each part of dataset 5
# url_parts_lst = [
#                 'https://cmu.box.com/shared/static/h8smvud07tif961a0ndk4mfl9utzlxj7',
#                 'https://cmu.box.com/shared/static/tfvlhiau15n59rpx1ffq8suwed7woewu'
#                 ]
# root_path = './ready_data/'
# for file_part_id in range(len(url_parts_lst)):
#     print('Downloading part {} of dataset 5...'.format(file_part_id))
#     filename = os.path.join(root_path, 'part{}'.format(file_part_id))
#     urllib.request.urlretrieve(url_parts_lst[file_part_id], filename)
#     print('Finished downloading to ' + filename)

# # Combining each part into the original .tar
# filename = 'dataset_p5.tar'
# destination = open(filename, 'wb')
# for filename_part in iglob(os.path.join(root_path, 'part*')):
#     shutil.copyfileobj(open(filename_part, 'rb'), destination)
# destination.close()

# print('Unpacking archive...')
# tar_temp = tarfile.open(filename)
# tar_temp.extractall(root_path)
# tar_temp.close()
# print('Finished unpacking.')
# os.remove(filename)

# # Remove the part archives
# for file_part_id in range(len(url_parts_lst)):
#     filename = os.path.join(root_path, 'part{}'.format(file_part_id))
#     os.remove(filename)

import os
import tarfile
import shutil
import requests
from glob import iglob

# -------------- FIX 1: Use requests instead of urllib ------------------
def download_file(url, filename):
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "*/*",
        "Connection": "keep-alive"
    }
    print(f"Downloading: {url}")

    with requests.get(url, headers=headers, stream=True) as r:
        r.raise_for_status()
        with open(filename, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    print("Saved to:", filename)

# -----------------------------------------------------------------------

url_lst = [
    'https://cmu.box.com/shared/static/aynuwosa6wsm5f2fvrrtughw7xpdpr0t?download=1',
    'https://cmu.box.com/shared/static/1w8brbboxnj4pjsjfrmc3yrb3arfrvww?download=1',
    'https://cmu.box.com/shared/static/84ss5nvy5tl2iz7j991m3b2a6e15xrve?download=1',
    'https://cmu.box.com/shared/static/cx4ku9tzw8t0rjci5cvhva5mrsyuglph?download=1'
]


root_path = './ready_data/'
os.makedirs(root_path, exist_ok=True)

# Download and unpack main 4 datasets
for idx, url in enumerate(url_lst):
    print(f"\n>>> Downloading dataset {idx + 1} / {len(url_lst)}")
    filename = os.path.join(root_path, f"temp{idx}.tar")

    download_file(url, filename)

    print("Unpacking archive...")
    tar = tarfile.open(filename)
    tar.extractall(root_path)
    tar.close()
    os.remove(filename)
    print("Finished unpacking.")

# ---------------- Dataset 5 (split into 2 parts) ------------------------

part_urls = [
    'https://cmu.box.com/shared/static/h8smvud07tif961a0ndk4mfl9utzlxj7',
    'https://cmu.box.com/shared/static/tfvlhiau15n59rpx1ffq8suwed7woewu'
]

print("\n>>> Downloading dataset 5 (two parts)...")

for i, url in enumerate(part_urls):
    part_file = os.path.join(root_path, f"part{i}")
    download_file(url, part_file)

# Combine into full tar
combined_tar = os.path.join(root_path, "dataset_p5.tar")
print("\nCombining parts into:", combined_tar)

with open(combined_tar, 'wb') as wfd:
    for part_file in sorted(iglob(os.path.join(root_path, "part*"))):
        with open(part_file, 'rb') as fd:
            shutil.copyfileobj(fd, wfd)

print("Unpacking dataset 5...")
tar = tarfile.open(combined_tar)
tar.extractall(root_path)
tar.close()

os.remove(combined_tar)

# remove part files
for part_file in iglob(os.path.join(root_path, "part*")):
    os.remove(part_file)

print("\n>>> ALL DATASETS DOWNLOADED AND UNPACKED SUCCESSFULLY <<<")
