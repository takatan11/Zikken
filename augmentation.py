"""Small label-preserving changes to BGR braille crops, training only."""
import cv2
import numpy as np
import random

def augment(image):
    h,w=image.shape[:2]
    m=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),random.uniform(-3,3),random.uniform(.98,1.04))
    m[0,2]+=random.uniform(-.015,.015)*w
    m[1,2]+=random.uniform(-.015,.015)*h
    im=cv2.warpAffine(image,m,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    im=np.clip((im.astype(np.float32)-127.5)*random.uniform(.9,1.1)+127.5+random.uniform(-18,18),0,255).astype(np.uint8)
    if random.random()<.15: im=cv2.GaussianBlur(im,(3,3),.5)
    return im
