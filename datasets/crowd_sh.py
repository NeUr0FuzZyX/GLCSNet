"""Load continuous video clips and HDF5 density maps for the benchmark datasets."""
import re
from pathlib import Path
import random

import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

def image_paths(folder):
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                  key=lambda p: (numeric_key(p), p.name))


def numeric_key(path):
    return tuple((0,int(part)) if part.isdigit() else (1,part.lower())
                 for part in re.split(r'(\d+)',Path(path).stem))


class ClipDataset(Dataset):
    def __init__(self,root,dataset,split,frames=4,crop_height=288,crop_width=352,roi_path=None):
        self.root=Path(root).resolve();self.dataset=dataset;self.split=split
        self.frame_number=frames;self.crop_height=crop_height;self.crop_width=crop_width
        self.roi=np.load(roi_path,allow_pickle=False).astype(np.float32) if roi_path else None
        self.transform=transforms.Compose([transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        folder=self.root/split
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        flat = image_paths(folder)
        videos = sorted((p for p in folder.iterdir() if p.is_dir() and image_paths(p)),
                        key=lambda p: (numeric_key(p), p.name))
        if flat:
            if dataset == "fdst" or videos:
                raise ValueError(f"{folder}: separate videos into folders without mixing flat and grouped frames")
            videos = [folder]
        if not videos:
            raise ValueError(f'No videos/images found in {folder}')
        self.im_list=[];self.records=[];self.clips=[]
        for video in videos:
            images=image_paths(video)
            if len(images)<frames:
                raise ValueError(f'{video}: need at least {frames} frames')
            if len({p.stem for p in images}) != len(images):
                raise ValueError(f"{video}: two images share the same H5 stem")
            offset=len(self.im_list)
            for index,path in enumerate(images):
                if not path.with_suffix('.h5').is_file():
                    raise FileNotFoundError(path.with_suffix('.h5'))
                self.im_list.append(str(path))
                self.records.append({'frame_index':offset+index,'video_id':video.name if video != folder else dataset,
                    'frame_in_video':index,'frame_id':path.relative_to(folder).as_posix(),'image':str(path)})
            starts=range(len(images)-frames+1) if split=='train' else range(0,len(images),frames)
            for start in starts:
                start=min(start,len(images)-frames)
                self.clips.append(tuple(range(offset+start,offset+start+frames)))
        if split=='train':
            for video in videos:
                with Image.open(image_paths(video)[0]) as image:
                    width,height=image.size
                if height<crop_height or width<crop_width:
                    raise ValueError(f'{video}: image {height}x{width} is smaller than crop {crop_height}x{crop_width}')

    def __len__(self):
        return len(self.clips)

    def __getitem__(self,index):
        indices=self.clips[index]
        images=[];targets=[];counts=[]
        with Image.open(self.im_list[indices[0]]) as first:
            width,height=first.size
        training=self.split=='train'
        top=random.randint(0,height-self.crop_height) if training else 0
        left=random.randint(0,width-self.crop_width) if training else 0
        flip=training and random.random()>0.5
        if self.roi is not None and self.roi.shape!=(height,width):
            raise ValueError(f'ROI {self.roi.shape} differs from image {(height,width)}')
        if training:
            target_h=self.crop_height//32*4;target_w=self.crop_width//32*4
            if self.roi is not None:
                mask=self.roi[top:top+self.crop_height,left:left+self.crop_width]
                if flip: mask=np.fliplr(mask)
                mask=cv2.resize(mask,(target_w,target_h))
            else:
                mask=np.ones((target_h,target_w),dtype=np.float32)
        for global_index in indices:
            path=Path(self.im_list[global_index])
            with Image.open(path) as image:
                image=image.convert('RGB')
                if image.size!=(width,height):
                    raise ValueError('Frames in one clip must have the same dimensions')
                if training:
                    image=image.crop((left,top,left+self.crop_width,top+self.crop_height))
                    if flip: image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                images.append(self.transform(image))
            with h5py.File(path.with_suffix('.h5'),'r') as file:
                density=np.asarray(file['density'],dtype=np.float32)
            if density.shape!=(height,width):
                raise ValueError(f'{path}: density and image shapes differ')
            if training:
                density=density[top:top+self.crop_height,left:left+self.crop_width]
                if flip: density=np.fliplr(density)
                density=cv2.resize(density,(target_w,target_h),interpolation=cv2.INTER_CUBIC)*(
                    self.crop_height*self.crop_width/(target_h*target_w))
                density=density*mask
                targets.append(torch.from_numpy(density.copy()).unsqueeze(0))
            elif self.roi is not None:
                density=density*self.roi
            counts.append(float(density.sum()))
        if training:
            return torch.stack(images),torch.stack(targets),torch.tensor(counts),torch.from_numpy(mask.copy())
        return torch.stack(images),torch.tensor(counts),torch.tensor(indices)


def make_dataset(config,split,data_dir=None,roi_path=None):
    return ClipDataset(data_dir or config['data_dir'],config['dataset'],split,config.get('frames',4),
        config.get('crop_height',288),config.get('crop_width',352),
        roi_path if roi_path is not None else config.get('actual_roi'))
