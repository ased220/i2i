import numpy as np
from split5 import rerank_slots, seen_idx
n=np.array([5,2,1])
x=np.zeros((8,56))
x[:,seen_idx]=[1,0,1,0,1,0,0,1]
base=np.array([5,4,3,2,1,1,1,3])
special=np.array([0,5,4,6,9,8,7,0])
order=np.lexsort((-rerank_slots(n,x,base,special),np.repeat(np.arange(len(n)),n)))
assert order.tolist()==[4,3,2,1,0,5,6,7]
assert np.array_equal(x[order,seen_idx],x[:,seen_idx])
print('slots OK')

