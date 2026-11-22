import unittest
import torch
from temporal_blend import gaussian_blend

class GaussianTests(unittest.TestCase):
 def test_gaussian_and_boundaries(self):
  x=torch.tensor([0.,1.,0.]).reshape(1,1,3,1,1)
  out=gaussian_blend(x,torch.zeros_like(x),None,1.,1.,1).flatten()
  g=torch.exp(torch.tensor(-.5))
  torch.testing.assert_close(out,torch.tensor([g/(1+g),1/(1+2*g),g/(1+g)]))
 def test_preserves_source_motion_and_masked_background(self):
  source=torch.arange(4.).reshape(1,1,4,1,1).expand(1,2,4,2,2)
  mask=torch.zeros(4,2,2);mask[:,:,0]=1
  edited=source+mask[None,None]*3
  torch.testing.assert_close(gaussian_blend(edited,source,mask,.8,1.,2),edited)
 def test_off_exact_and_dtype(self):
  x=torch.randn(1,4,4,3,3,dtype=torch.float16)
  self.assertIs(gaussian_blend(x,x,None,0),x)
  self.assertEqual(gaussian_blend(x,torch.zeros_like(x),None,.5).dtype,x.dtype)
if __name__=='__main__':unittest.main()
