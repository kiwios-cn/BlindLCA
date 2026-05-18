import csv, shutil
from pathlib import Path
from PIL import Image
import numpy as np

src_images = Path('/Users/fsr/Downloads/coffee-datasets/leaf/images')
dst_root = Path('/Users/fsr/worker/BlindLCA/datasets/leaves/group_all_uniform')
csv_path = Path('/Users/fsr/Downloads/coffee-datasets/leaf/dataset.csv')

good, defects = [], {}
with open(csv_path) as f:
    reader = csv.DictReader(f)
    for row in reader:
        img_id = row['id']
        miner = int(row['miner'])
        rust = int(row['rust'])
        phoma = int(row['phoma'])
        cercospora = int(row['cercospora'])
        if miner==0 and rust==0 and phoma==0 and cercospora==0:
            good.append(img_id)
        else:
            types = [t for t, v in [('miner',miner),('rust',rust),('phoma',phoma),('cercospora',cercospora)] if v]
            label = '_'.join(types)
            defects.setdefault(label, []).append(img_id)

test_dir = dst_root / 'test'
gt_dir = dst_root / 'ground_truth'

# good
good_dir = test_dir / 'good'
good_dir.mkdir(parents=True, exist_ok=True)
for img_id in good:
    src = src_images / f'{img_id}.jpg'
    if src.exists():
        shutil.copy2(src, good_dir / f'{img_id}.jpg')
print(f'good: {len(good)}')

# defects
for label, ids in defects.items():
    (test_dir / label).mkdir(parents=True, exist_ok=True)
    (gt_dir / label).mkdir(parents=True, exist_ok=True)
    for img_id in ids:
        src = src_images / f'{img_id}.jpg'
        if src.exists():
            shutil.copy2(src, test_dir / label / f'{img_id}.jpg')
        mask = Image.fromarray(np.zeros((512, 512), dtype=np.uint8))
        mask.save(gt_dir / label / f'{img_id}.tiff')
    print(f'{label}: {len(ids)}')

print('All done!')
