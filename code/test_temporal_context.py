"""Frame selection, CFG isolation, padding and actual attention regression tests."""
import unittest
from types import SimpleNamespace
import torch
from diffusers.models.attention_processor import Attention
from backends import frame_context_indices,frame_context_kv,ImageAttentionProcessor
from attention_ext import bounded_sdpa
from options import SELF_ATTENTION_CONTEXTS

class TemporalContextTests(unittest.TestCase):
    def test_all_combinations_keep_self_and_unique_valid_neighbors(self):
        for f in (1,2,3,8):
            for mode in SELF_ATTENTION_CONTEXTS[:-1]:
                for i,row in enumerate(frame_context_indices(f,mode)):
                    self.assertEqual(row[0],i)
                    self.assertEqual(len(row),len(set(row)))
                    self.assertTrue(all(0<=j<f for j in row))
        self.assertEqual(frame_context_indices(3,'self_reference_previous_next'),[[0,1],[1,0,2],[2,1]])

    def test_gather_does_not_cross_cfg_and_masks_padding(self):
        f=3;k=torch.arange(6.).reshape(6,1,1)
        keys,values,mask=frame_context_kv(k,k,f,'self_reference_previous_next')
        for group in range(2):
            for i,row in enumerate(frame_context_indices(f,'self_reference_previous_next')):
                b=group*f+i
                self.assertEqual(keys[b,:,0][mask[b,0,0]].tolist(),[float(group*f+j) for j in row])
        out=bounded_sdpa(torch.zeros_like(k)[:,None],keys[:,None],values[:,None],attention_mask=mask)
        expected=torch.tensor([.5,1.,1.5,3.5,4.,4.5]).reshape_as(out)
        torch.testing.assert_close(out,expected)

    def test_processor_explicit_and_fused_agree(self):
        class Recorder:
            c=dict(attention_heads=0,attention_query_chunk=2)
            image_query_limit=0;tokens=[]
            def wants_image(self,cross):return self.record
            def wants_heat(self):return False
            def image(self,name,p,cross,*args):return p
        torch.manual_seed(0)
        for mode in SELF_ATTENTION_CONTEXTS:
            r=Recorder();owner=SimpleNamespace(context=SimpleNamespace(frames=3),least_channel=0,recorder=r,self_attention_context=mode)
            attn=Attention(query_dim=8,heads=2,dim_head=4)
            processor=ImageAttentionProcessor(owner,'test')
            x=torch.randn(6,4,8)
            r.record=False;a=processor(attn,x)
            r.record=True;b=processor(attn,x)
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
            self.assertTrue(torch.isfinite(a).all())
            # Independent variable-length per-frame oracle: no padded gather path.
            for group in range(2):
                for frame,indices in enumerate(frame_context_indices(3,mode)):
                    i=group*3+frame
                    context=torch.cat([x[group*3+j] for j in indices])
                    def split(z):return z.reshape(-1,2,4).transpose(0,1)
                    q=split(attn.to_q(x[i]));k=split(attn.to_k(context));v=split(attn.to_v(context))
                    expected=torch.nn.functional.scaled_dot_product_attention(q,k,v)
                    expected=expected.transpose(0,1).reshape(4,8)
                    expected=attn.to_out[1](attn.to_out[0](expected))
                    torch.testing.assert_close(a[i],expected,atol=1e-6,rtol=1e-5)

if __name__=='__main__':unittest.main()
