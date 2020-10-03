import os
import urllib.request
import tarfile

url_lst = ['https://cmu.box.com/shared/static/aynuwosa6wsm5f2fvrrtughw7xpdpr0t.tar',
            'https://cmu.box.com/shared/static/1w8brbboxnj4pjsjfrmc3yrb3arfrvww.tar',
            'https://cmu.box.com/shared/static/84ss5nvy5tl2iz7j991m3b2a6e15xrve.tar']

root_path = './Data/ready_data/'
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
