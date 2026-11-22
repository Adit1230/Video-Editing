import sys
from pathlib import Path
# Experiment modules run against the code they were written for (motion hooks live only in that snapshot).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code_snapshots' / 'temporal_study'))
import unittest
import torch
from motion_consistency import MotionConsistency

def config(method):return dict(motion_method=method,motion_strength=1.,motion_sigma=1.,motion_start=0.,motion_end=1.,steps=3,motion_flow_threshold=.1,motion_feature_threshold=.8)
def translated():
 flow=torch.zeros(2,5,5);flow[0]=1
 return {(0,1):flow,(1,0):-flow}

class MotionTests(unittest.TestCase):
 def test_warp_direction_and_cycle_rejection(self):
  m=MotionConsistency(config('flow_latent'),2,flows=translated())
  v=torch.arange(5.).expand(1,1,5,5)
  warped,valid=m.warp(v,0,1)
  torch.testing.assert_close(warped[0,0,2,:4],torch.arange(1.,5.))
  self.assertEqual(valid[0,0,2].tolist(),[1,1,1,1,0])
  bad=translated();bad[1,0]=torch.zeros_like(bad[1,0]);m=MotionConsistency(config('flow_latent'),2,flows=bad)
  self.assertEqual(m.warp(v,0,1)[1].sum().item(),0.)
 def test_motion_alignment_does_not_blur_translated_residual(self):
  m=MotionConsistency(config('flow_latent'),2,flows=translated())
  x=torch.zeros(1,1,2,5,5);x[:,:,0,:,1]=1;x[:,:,1,:,2]=1
  torch.testing.assert_close(m.blend_latents(x,torch.zeros_like(x),None,0),x)
 def test_mask_keeps_background_and_zero_strength_is_identity(self):
  m=MotionConsistency(config('flow_latent'),2,torch.zeros(2,1,5,5),translated())
  x=torch.randn(2,3,2,5,5)
  torch.testing.assert_close(m.blend_latents(x,torch.zeros_like(x),None,0),x)
  m.c['motion_strength']=0
  torch.testing.assert_close(m.blend_latents(x,torch.zeros_like(x),torch.ones(2,5,5),0),x)
 def test_attention_cfg_isolation_and_self_when_occluded(self):
  flows=translated();flows[1,0]=torch.zeros_like(flows[1,0])
  m=MotionConsistency(config('flow_attention'),2,flows=flows)
  q=k=torch.zeros(4,25,2);v=torch.stack([torch.ones(25,2)*a for a in (1,2,10,20)])
  out=m.attention(q,k,v,torch.zeros(4,1,25,2),1,1.)
  torch.testing.assert_close(out.reshape(4,25,2),v)
 def test_keyframes_are_not_modified(self):
  cfg=config('keyframe');m=MotionConsistency(cfg,5)
  zero=torch.zeros(2,5,5)
  for i in range(5):
   for j in m.keyframes():
    if i!=j:m.flows[i,j]=zero;m.flows[j,i]=zero
  x=torch.arange(5.).reshape(1,1,5,1,1).expand(1,1,5,5,5).clone()
  out=m.blend_latents(x,torch.zeros_like(x),None,0)
  torch.testing.assert_close(out[:,:,m.keyframes()],x[:,:,m.keyframes()])
  self.assertGreater((out-x).abs().sum().item(),0)
 def test_feature_correspondence_tracks_permutation(self):
  m=MotionConsistency(config('feature'),2)
  q=torch.eye(16)[None].repeat(2,1,1);q[1]=q[1].flip(0)
  y=torch.zeros(2,16,1);y[0,:,0]=torch.arange(16.)
  m.features('up_blocks.test',0,'source',q,y)
  out=m.features('up_blocks.test',0,'edit',q,y)
  torch.testing.assert_close(out[0,:,0],torch.arange(16.)/2)
  torch.testing.assert_close(out[1,:,0],torch.arange(16.).flip(0)/2)
  self.assertEqual(m.stats['feature_updates'],1)
 def test_real_processor_captures_stream_source_and_updates_edit(self):
  from types import SimpleNamespace
  from diffusers.models.attention_processor import Attention
  from backends import ImageAttentionProcessor
  class Recorder:
   c=dict(attention_heads=0,attention_query_chunk=16)
   image_query_limit=0;tokens=[];mode='invert';step=0;stream_active=True
   def wants_image(self,cross):return False
   def wants_heat(self):return False
  for method in ('feature','flow_attention'):
   r=Recorder();flows={(0,1):torch.zeros(2,4,4),(1,0):torch.zeros(2,4,4)}
   motion=MotionConsistency(config(method),2,flows=flows)
   owner=SimpleNamespace(context=SimpleNamespace(frames=2),least_channel=0,recorder=r,self_attention_context='self_reference_previous',motion=motion)
   attn=Attention(query_dim=16,heads=2,dim_head=8)
   processor=ImageAttentionProcessor(owner,'up_blocks.test.attn1')
   x=torch.eye(16)[None].repeat(2,1,1);x[1]=x[1].flip(0)
   processor(attn,x)
   r.mode='edit';out=processor(attn,x.repeat(2,1,1))
   self.assertTrue(torch.isfinite(out).all())
   self.assertGreater(motion.stats['feature_updates' if method=='feature' else 'attention_updates'],0)
   if method=='feature':self.assertGreater(motion.stats['feature_valid_sum'],0)
 def test_clean_zero_strength_and_preserved_constant_edit(self):
  cfg=config('flow_clean');m=MotionConsistency(cfg,2,flows=translated())
  x=torch.ones(1,2,2,5,5);source=torch.randn_like(x)
  # A constant edit residual should remain constant after aligned aggregation.
  torch.testing.assert_close(m.blend_clean(source+x,source,None,0),source+x)
  cfg['motion_strength']=0
  torch.testing.assert_close(m.blend_clean(x,torch.zeros_like(x),None,0),x)
 def test_clean_rejects_incompatible_edits(self):
  cfg=config('flow_confident');m=MotionConsistency(cfg,2,flows=translated());m.source_images=torch.zeros(2,3,5,5)
  x=torch.zeros(1,2,2,5,5);x[:,:,1]=10
  torch.testing.assert_close(m.blend_clean(x,torch.zeros_like(x),None,0),x)
 def test_single_donor_selection_is_fixed_across_steps(self):
  cfg=config('flow_single');m=MotionConsistency(cfg,2,flows=translated());m.source_images=torch.zeros(2,3,5,5)
  x=torch.ones(1,2,2,5,5)
  m.blend_clean(x,torch.zeros_like(x),None,0);choices={k:v.clone() for k,v in m.donor_choices.items()}
  m.blend_clean(x*.5,torch.zeros_like(x),None,1)
  for k,v in choices.items():torch.testing.assert_close(v,m.donor_choices[k])
 def test_soft_confidence_is_smooth_and_zero_strength_is_identity(self):
  cfg=config('flow_soft');cfg.update(motion_flow_threshold=1.,motion_soft_tau_app=.12,motion_soft_tau_dis=1.)
  m=MotionConsistency(cfg,2,flows=translated());m.source_images=torch.zeros(2,3,5,5)
  soft=m.soft_valid(0,1,5,5,'cpu')[0,0,2]
  self.assertEqual(soft[:4].tolist(),[1.,1.,1.,1.]);self.assertEqual(soft[4].item(),0.)
  off=translated();off[1,0]=-off[1,0]*.5;m=MotionConsistency(cfg,2,flows=off)
  s=m.soft_valid(0,1,5,5,'cpu')[0,0,2,0].item();self.assertTrue(0.<s<1.,s)
  m=MotionConsistency(cfg,2,torch.ones(2,1,5,5),translated());m.source_images=torch.zeros(2,3,5,5)
  x=torch.randn(1,3,2,5,5);m.c['motion_strength']=0.
  torch.testing.assert_close(m.blend_clean(x,torch.zeros_like(x),torch.ones(2,5,5),0),x)
 def test_soft_matches_aligned_residual_and_downweights_disagreement(self):
  cfg=config('flow_soft');cfg.update(motion_flow_threshold=1.,motion_soft_tau_app=.12,motion_soft_tau_dis=.5)
  m=MotionConsistency(cfg,2,torch.ones(2,1,5,5),translated());m.source_images=torch.zeros(2,3,5,5)
  x=torch.zeros(1,1,2,5,5);x[:,:,0,:,1]=1;x[:,:,1,:,2]=1
  out=m.blend_clean(x,torch.zeros_like(x),torch.ones(2,5,5),0)
  torch.testing.assert_close(out[:,:,1,:,1:],x[:,:,1,:,1:])  # aligned donor: nothing to change
  y=torch.zeros(1,1,2,5,5);y[:,:,1]=3.  # donor disagrees by 3 >> tau: weight ~exp(-36)
  m2=MotionConsistency(cfg,2,torch.ones(2,1,5,5),translated());m2.source_images=torch.zeros(2,3,5,5)
  out=m2.blend_clean(y,torch.zeros_like(y),torch.ones(2,5,5),0)
  self.assertLess((out-y).abs().max().item(),1e-3)
 def test_tokenflow_keeps_keyframes_and_interpolates_between_them(self):
  cfg=config('tokenflow');cfg['motion_key_interval']=4;cfg['motion_strength']=1.;f=5;n=4
  m=MotionConsistency(cfg,f)
  tokens=torch.eye(n)[None].repeat(f,1,1)  # identical, distinct tokens: nearest neighbour is identity
  m.tokenflow('a',0,'source',tokens,torch.zeros(f,n,2))
  y=torch.stack([torch.full((n,2),float(i*i)) for i in range(f)])  # quadratic: interpolating keys 0 and 4 differs from each frame's own output
  out=m.tokenflow('a',0,'edit',tokens,y.clone())
  self.assertEqual(m.key_indices(),[0,4])
  torch.testing.assert_close(out[0],y[0]);torch.testing.assert_close(out[4],y[4])
  for i in (1,2,3):torch.testing.assert_close(out[i],torch.full((n,2),i/4*16.))  # (4-i)/4*y0 + i/4*y4
  self.assertFalse(torch.allclose(out[2],y[2]))
 def test_tokenflow_follows_permuted_correspondence_and_cfg_groups(self):
  cfg=config('tokenflow');cfg['motion_key_interval']=2;f=3;n=3;m=MotionConsistency(cfg,f)
  base=torch.eye(n);perm=torch.tensor([2,0,1])
  tokens=torch.stack([base,base[perm],base])  # frame 1 tokens are a permutation of key-frame tokens
  m.tokenflow('a',0,'source',tokens,torch.zeros(f,n,1))
  y=torch.zeros(2*f,n,1);y[:f]=-5.;key_values=torch.tensor([10.,20.,30.])[:,None]
  y[f+0]=key_values;y[f+2]=key_values
  out=m.tokenflow('a',0,'edit',torch.cat([tokens,tokens]),y.clone())
  torch.testing.assert_close(out[:f],y[:f])  # unconditional group untouched
  idx=(tokens[1]@tokens[0].T).argmax(-1);torch.testing.assert_close(out[f+1],key_values[idx])

 def _map_config(self,kind='both',strength=1.):
  cfg=config('flow_attnmap');cfg.update(motion_flow_threshold=1.,motion_attnmap=kind,motion_strength=strength);return cfg
 def _stochastic(self,*shape,seed=0):
  g=torch.Generator().manual_seed(seed);return torch.rand(*shape,generator=g).softmax(-1)
 def test_self_map_blend_preserves_row_mass_and_identity_cases(self):
  m=MotionConsistency(self._map_config(),2,flows=translated())
  own=self._stochastic(2,2,25,25);out=m.blend_self_maps(own,5)
  torch.testing.assert_close(out.sum(-1),own.sum(-1))
  self.assertGreater((out-own).abs().max().item(),1e-4)
  m.c['motion_strength']=0.;torch.testing.assert_close(m.blend_self_maps(own,5),own)
  m=MotionConsistency(self._map_config(),2,torch.zeros(2,1,5,5),translated())
  torch.testing.assert_close(m.blend_self_maps(own,5),own)  # masked out: background untouched
  bad=translated();bad[1,0]=torch.zeros_like(bad[1,0]);m=MotionConsistency(self._map_config(),2,flows=bad)
  torch.testing.assert_close(m.blend_self_maps(own,5),own)  # cycle-inconsistent flow: no blend
 def test_self_map_blend_keeps_already_warp_consistent_maps(self):
  m=MotionConsistency(self._map_config(),2,flows=translated())
  a0=self._stochastic(1,25,25);idx,valid,_=m.attn_geom(1,0,5,'cpu')
  a1=a0[:,idx][:,:,idx];own=torch.stack([a0,a1])
  out=m.blend_self_maps(own,5)
  rows=(valid>0).nonzero()[:,0]
  torch.testing.assert_close(out[1][:,rows],own[1][:,rows])
 def test_cross_map_blend_keeps_rows_normalised_and_follows_flow(self):
  m=MotionConsistency(self._map_config('cross'),2,flows=translated())
  p0=self._stochastic(1,1,25,7);idx,valid,_=m.attn_geom(1,0,5,'cpu')
  p1=p0[:,:,idx];probs=torch.cat([p0,p1]);out=m.blend_cross_maps(probs,5)
  torch.testing.assert_close(out.sum(-1),torch.ones(2,1,25))
  rows=(valid>0).nonzero()[:,0];torch.testing.assert_close(out[1][:,rows],probs[1][:,rows])
  other=torch.cat([p0,self._stochastic(1,1,25,7,seed=3)]);out=m.blend_cross_maps(other,5)
  self.assertFalse(torch.allclose(out[1],other[1]))
  torch.testing.assert_close(out.sum(-1),torch.ones(2,1,25))
 def test_attnmap_matches_plain_attention_without_flow_support(self):
  bad={(0,1):torch.zeros(2,5,5),(1,0):torch.ones(2,5,5)*9}  # cycle error far above threshold everywhere
  m=MotionConsistency(self._map_config('both'),2,flows=bad)
  class Rec:
   def wants_image(self,cross):return False
  f,heads,n,d=2,2,25,4;g=torch.Generator().manual_seed(1)
  q=torch.randn(f,heads,n,d,generator=g);k=torch.randn(f,heads,2*n,d,generator=g);v=torch.randn(f,heads,2*n,d,generator=g)
  mask=torch.ones(f,1,1,2*n,dtype=torch.bool)
  out=m.attnmap('x',Rec(),q,k,v,mask,False,.5,8)
  ref=torch.softmax(q@k.transpose(-1,-2)*.5,-1)@v
  torch.testing.assert_close(out,ref,atol=1e-5,rtol=1e-5)

 def test_attention_and_tokenflow_settings_are_independent_of_the_latent_method(self):
  cfg=config('flow_clean');cfg.update(attnmap_kind='both',attnmap_strength=.7,attnmap_start=.1,attnmap_end=.9,tokenflow_strength=.5,tokenflow_start=0.,tokenflow_end=.6)
  m=MotionConsistency(cfg,2,flows=translated())
  self.assertEqual(m.attn_settings(),('both',.7,.1,.9));self.assertEqual(m.tokenflow_settings(),(.5,0.,.6))
  # a latent method with nothing else enabled leaves both switched off
  cfg=config('flow_clean');cfg.update(attnmap_kind='none',tokenflow_strength=0.,attnmap_strength=.6,attnmap_start=0.,attnmap_end=1.,tokenflow_start=0.,tokenflow_end=1.)
  m=MotionConsistency(cfg,2,flows=translated());self.assertEqual(m.attn_settings()[0],'none');self.assertEqual(m.tokenflow_settings()[0],0.)
  # legacy method names keep using motion_strength
  cfg=config('flow_attnmap');cfg.update(motion_attnmap='self',motion_strength=.4)
  self.assertEqual(MotionConsistency(cfg,2,flows=translated()).attn_settings()[:2],('self',.4))
  cfg=config('tokenflow');cfg.update(motion_strength=.8)
  self.assertEqual(MotionConsistency(cfg,2).tokenflow_settings()[0],.8)
 def test_tokenflow_strength_key_drives_the_blend_when_combined_with_a_latent_method(self):
  cfg=config('flow_clean');cfg['motion_strength']=0.  # latent strength must not leak into the TokenFlow blend
  cfg.update(attnmap_kind='none',attnmap_strength=.6,attnmap_start=0.,attnmap_end=1.,tokenflow_strength=1.,tokenflow_start=0.,tokenflow_end=1.,motion_key_interval=4)
  f=5;n=4;m=MotionConsistency(cfg,f);tokens=torch.eye(n)[None].repeat(f,1,1)
  m.tokenflow('a',0,'source',tokens,torch.zeros(f,n,2))
  y=torch.stack([torch.full((n,2),float(i*i)) for i in range(f)]);out=m.tokenflow('a',0,'edit',tokens,y.clone())
  torch.testing.assert_close(out[2],torch.full((n,2),8.))  # propagated although motion_strength is 0
  cfg['tokenflow_strength']=0.;off=MotionConsistency(cfg,f);off.tokenflow('a',0,'source',tokens,torch.zeros(f,n,2))
  torch.testing.assert_close(off.tokenflow('a',0,'edit',tokens,y.clone()),y)  # control: strength 0 leaves outputs alone

if __name__=='__main__':unittest.main()

