# convert anaconda xml file to requirement.txt (for virtualenv)
# author: tijsmaas (https://gist.github.com/tijsmaas/00bf6aa4fa02e4f9a7e41f5ac2c26cff)
# (modified by Lavender Jiang)

import ruamel.yaml
import argparse

parser = argparse.ArgumentParser(description='(anaconda) environment.yml -> (pip) requirements.txt')
parser.add_argument('-i', metavar='environment_yml_file', type=str, default='env_gpu.yml', help='the input file')
parser.add_argument('-o', type=str, default='requirements.txt', help='the output file')
args = parser.parse_args()
basepath = args.i.replace("\\",'/').rsplit('/', maxsplit=1)[0]
out_file = args.o
if out_file == None:
    out_file = basepath + '/' + 'requirements.txt'
print(args.i, '->', out_file)

yaml = ruamel.yaml.YAML()
data = yaml.load(open(args.i))

requirements = []
for dep in data['dependencies']:
    if isinstance(dep, str):
        arr = dep.split('=')
        package = arr[0]
        package_version = arr[1]
        if len(arr) == 3:
            python_version = arr[2]
            if python_version == '0':
                continue
        if package != 'python':
            requirements.append(package + '==' + package_version)
    elif isinstance(dep, dict):
        for preq in dep.get('pip', []):
            requirements.append(preq)

with open(out_file, 'w') as fp:
    for requirement in requirements:
       print(requirement, file=fp)

print('Intall dependencies within the right python environment using:')
print('pip install -r '+out_file)