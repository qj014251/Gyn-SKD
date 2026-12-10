"""Create 80 entirely artificial images and records for data-pipeline tests."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('data/synthetic'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'images').mkdir(exist_ok=True)
    rng=np.random.default_rng(42);rows=[]
    for i in range(80):
        sid=f'SYN{i:04}';path=f'images/{sid}.png'
        Image.fromarray(rng.integers(0,256,(224,224,3),dtype=np.uint8)).save(a.output/path)
        rows.append(dict(sample_id=sid,image_path=path,text=f'人工合成记录{i}，用于软件测试，无临床含义。',label=i%2,source=['A','B'][(i//2)%2],pregnancy=(i//4)%2))
    pd.DataFrame(rows).to_csv(a.output/'cases.csv',index=False)
    print(a.output/'cases.csv')

if __name__=='__main__':main()
