from glob import iglob
import shutil
import os
import urllib.request
import tarfile

url_lst = ['https://cmu.box.com/shared/static/aynuwosa6wsm5f2fvrrtughw7xpdpr0t.tar',
            'https://cmu.box.com/shared/static/1w8brbboxnj4pjsjfrmc3yrb3arfrvww.tar',
            'https://cmu.box.com/shared/static/84ss5nvy5tl2iz7j991m3b2a6e15xrve.tar',
            'https://cmu.box.com/shared/static/xow31t2u9miyaw5u8niyv8r4oavcy5yj.tar']

root_path = './ready_data/'
for file_id in range(len(url_lst)):
    print('Downloading {} of {}...'.format(file_id+1, len(url_lst)))
    filename = os.path.join(root_path, 'temp{}.tar'.format(file_id))
    urllib.request.urlretrieve(url_lst[file_id], filename)
    print('Finished downloading to ' + filename)

    # Downloaded file will be an archive file. Need to unpack it
    # first.
    print('Unpacking archive...')
    tar_temp = tarfile.open(filename)
    tar_temp.extractall(root_path)
    tar_temp.close()
    print('Finished unpacking.')

    # After finishing with unpacking, will delete the archive file.
    os.remove(filename)

# Download each part of dataset 5
url_parts_lst = ['https://cmu.box.com/shared/static/780zgrfn7jssqzuhwou7wtwhxszdg2tp',
                'https://cmu.box.com/shared/static/o86diz1ecfnw4h5dl5xs86w0ezwzhpat']
root_path = './ready_data/'
for file_part_id in range(len(url_parts_lst)):
    print('Downloading part {} of dataset 5...'.format(file_part_id))
    filename = os.path.join(root_path, 'part{}'.format(file_part_id))
    urllib.request.urlretrieve(url_lst[file_id], filename)
    print('Finished downloading to ' + filename)

# Combining each part into the original .tar
filename = 'dataset_p5.tar'
destination = open(filename, 'wb')
for filename_part in iglob(os.path.join(root_path, 'part*')):
    shutil.copyfileobj(open(filename_part, 'rb'), destination)
destination.close()

print('Unpacking archive...')
tar_temp = tarfile.open(filename)
tar_temp.extractall(root_path)
tar_temp.close()
print('Finished unpacking.')
os.remove(filename)

# Remove the part archives
for file_part_id in range(len(url_parts_lst)):
    filename = os.path.join(root_path, 'part{}'.format(file_part_id))
    os.remove(filename)
