import os
import argparse

parser = argparse.ArgumentParser(description='generate namelist')
# parser.add_argument('--base_dir', type=str, required=True, help='data directory.')
# parser.add_argument('--result_file', type=str, required=True, help="result file.")
args = parser.parse_args()
# base_dir = args.base_dir
# result_file = args.result_file

# base_dir = "<DATA_ROOT>/got10k/"  # replace it with your own path
# result_file = "<DATA_ROOT>/got10k.namelist"
# base_dir = "<DATA_ROOT>/lasot/"  # replace it with your own path
# result_file = "<DATA_ROOT>/lasot.namelist"
# base_dir = "<DATA_ROOT>/vid/"  # replace it with your own path
# result_file = "<DATA_ROOT>/vid.namelist"
# base_dir = "<DATA_ROOT>/coco/"  # replace it with your own path
# result_file = "<DATA_ROOT>/coco.namelist"
base_dir = "<DATA_ROOT>/GOT10K/"  # replace it with your own path
result_file = "<DATA_ROOT>/got10k.namelist"

assert (base_dir.endswith('/'))
fnames = []
for root, dirs, files in os.walk(base_dir):
    for file in files:
        path = os.path.join(root, file)
        if not os.path.exists(path):
            print("%s doesn't exist.")
        rela_path = path.replace(base_dir, "")
        fnames.append(rela_path)


with open(result_file, 'w') as fout:
    for name in fnames:
        fout.write(name + '\n')
