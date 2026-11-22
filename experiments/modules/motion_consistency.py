"""Inference-only motion and source-feature correspondence interventions.

These are controlled pipeline extensions, not reproductions of FLATTEN/TokenFlow.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

class MotionConsistency:
    def __init__(self, config, frames, masks=None, flows=None):
        self.c=config; self.frames=frames;self.masks=masks
        self.flows=flows or {};self.grids={};self.softs={};self.source_features={};self.source_images=None;self.donor_choices={}
        self.stats=dict(flow_pairs=len(self.flows),latent_updates=0,attention_updates=0,feature_updates=0,keyframe_updates=0,feature_valid_sum=0.,feature_valid_count=0)

    @classmethod
    def build(cls,c,images,masks,device):
        obj=cls(c,len(images),masks)
        if c['motion_method'] in ('none','feature','tokenflow') and obj.attn_settings()[0]=='none':return obj
        from torchvision.models.optical_flow import raft_small,Raft_Small_Weights
        weights=Raft_Small_Weights.DEFAULT
        model=raft_small(weights=weights,progress=False).to(device).eval()
        # RAFT operates on 256 px frames; vector fields are scaled at each UNet grid.
        ims=torch.from_numpy(np.stack([np.asarray(im.resize((256,256))) for im in images]).copy()).permute(0,3,1,2).to(device).float()/255
        pairs=set()
        for i in range(obj.frames):
            donors=obj.keyframes() if c['motion_method']=='keyframe' else obj.neighbors(i)
            for j in donors:
                if i!=j:pairs.update(((i,j),(j,i)))
        with torch.inference_mode():
            for i,j in sorted(pairs):
                a,b=weights.transforms()(ims[i:i+1],ims[j:j+1])
                obj.flows[i,j]=model(a,b,num_flow_updates=12)[-1][0].float().cpu()
        obj.source_images=ims.float().cpu()
        del model,ims
        torch.cuda.empty_cache()
        obj.stats['flow_pairs']=len(obj.flows)
        print('Motion correspondence: RAFT-small,',len(obj.flows),'directed pairs at 256px',flush=True)
        return obj

    def attn_settings(self):
        """(kind, strength, start, end) of attention-map blending; legacy method flow_attnmap or the independent attnmap_* keys."""
        c=self.c
        if c['motion_method']=='flow_attnmap':return c['motion_attnmap'],c['motion_strength'],c['motion_start'],c['motion_end']
        return c.get('attnmap_kind','none'),c.get('attnmap_strength',.6),c.get('attnmap_start',0.),c.get('attnmap_end',1.)

    def tokenflow_settings(self):
        """(strength, start, end) of TokenFlow-style propagation; legacy method tokenflow or the independent tokenflow_* keys."""
        c=self.c
        if c['motion_method']=='tokenflow':return c['motion_strength'],c['motion_start'],c['motion_end']
        return c.get('tokenflow_strength',0.),c.get('tokenflow_start',0.),c.get('tokenflow_end',1.)

    def neighbors(self,i):return sorted(set(j for j in (i,(self.frames-1)//2,i-1,i+1) if 0<=j<self.frames))
    def keyframes(self):return sorted(set((0,(self.frames-1)//2,self.frames-1)))

    def geometry(self,i,j,h,w,device):
        key=(i,j,h,w,str(device))
        if key in self.grids:return self.grids[key]
        flow=self.flows[i,j].to(device)[None]
        fh,fw=flow.shape[-2:]
        resized=F.interpolate(flow,size=(h,w),mode='bilinear',align_corners=False)[0]
        y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        px=x+resized[0]*w/fw;py=y+resized[1]*h/fh
        grid=torch.stack((2*(px+.5)/w-1,2*(py+.5)/h-1),-1)[None].float()
        valid=(px>=0)&(px<=w-1)&(py>=0)&(py<=h-1)
        # Forward/backward agreement measured in the original flow grid, not latent pixels.
        reverse=F.interpolate(self.flows[j,i].to(device)[None],size=(h,w),mode='bilinear',align_corners=False)
        reverse=F.grid_sample(reverse,grid,align_corners=False,padding_mode='zeros')[0]
        cycle=(resized+reverse).square().sum(0).sqrt()
        valid &= cycle<self.c['motion_flow_threshold']
        # Smooth counterpart of the hard test: 1 at perfect cycle agreement, e^-1 at the threshold.
        inside=((px>=0)&(px<=w-1)&(py>=0)&(py<=h-1)).float()
        self.softs[key]=(torch.exp(-(cycle/self.c['motion_flow_threshold']).square())*inside)[None,None]
        self.grids[key]=(grid,valid.float()[None,None])
        return self.grids[key]

    def soft_valid(self,i,j,h,w,device):
        if i==j:return torch.ones(1,1,h,w,device=device)
        self.geometry(i,j,h,w,device)
        return self.softs[(i,j,h,w,str(device))]

    def warp(self,value,i,j):
        # value is donor j: G,C,H,W, result in destination i coordinates.
        if i==j:return value,torch.ones_like(value[:1,:1])
        h,w=value.shape[-2:];grid,valid=self.geometry(i,j,h,w,value.device)
        return F.grid_sample(value.float(),grid.expand(value.shape[0],-1,-1,-1),align_corners=False,padding_mode='zeros').to(value),valid

    def mask(self,h,w,device):
        if self.masks is None:return torch.ones(self.frames,1,h,w,device=device)
        m=self.masks.to(device).float()
        if m.ndim==3:m=m[:,None]
        return F.interpolate(m,size=(h,w),mode='bilinear',align_corners=False).clamp(0,1)

    def blend_latents(self,edited,source,mask,step):
        if self.c['motion_method'] not in ('flow_latent','keyframe'):return edited
        p=step/max(self.c['steps']-1,1)
        if not self.c['motion_start']<=p<=self.c['motion_end']:return edited
        delta=(edited-source).float();b,c,f,h,w=delta.shape
        m=self.mask(h,w,edited.device) if mask is None else mask[:,None].to(delta)
        if m.shape[-2:]!=(h,w):m=F.interpolate(m,size=(h,w),mode='bilinear',align_corners=False)
        result=delta.clone()
        for i in range(f):
            if self.c['motion_method']=='keyframe' and i in self.keyframes():continue
            donors=self.keyframes() if self.c['motion_method']=='keyframe' else [j for j in (i-1,i+1) if 0<=j<f]
            total=delta[:,:,i].clone();denom=torch.ones(b,1,h,w,device=delta.device)
            for j in donors:
                warped,valid=self.warp(delta[:,:,j],i,j)
                donor_mask,_=self.warp(m[j:j+1],i,j)
                conf=valid*donor_mask*m[i:i+1]
                weight=math.exp(-.5*((i-j)/self.c['motion_sigma'])**2) if self.c['motion_method']=='flow_latent' else 1./max(abs(i-j),1)
                total+=weight*conf*warped;denom+=weight*conf
            result[:,:,i]+=self.c['motion_strength']*m[i:i+1]*(total/denom-delta[:,:,i])
        k='keyframe_updates' if self.c['motion_method']=='keyframe' else 'latent_updates';self.stats[k]+=1
        return (source.float()+result).to(edited)

    def blend_clean(self,edited,source,mask,step):
        method=self.c['motion_method']
        p=step/max(self.c['steps']-1,1)
        if method not in ('flow_clean','flow_confident','flow_single','flow_soft') or not self.c['motion_start']<=p<=self.c['motion_end']:return edited
        delta=edited.float()-source.float();b,c,f,h,w=delta.shape
        m=self.mask(h,w,edited.device) if mask is None else mask[:,None].to(delta)
        result=delta.clone()
        for i in range(f):
            candidates=[];confidence=[]
            for j in (i-1,i+1):
                if not 0<=j<f:continue
                warped,valid=self.warp(delta[:,:,j],i,j)
                donor_mask,_=self.warp(m[j:j+1],i,j)
                conf=valid*donor_mask*m[i:i+1]
                if method=='flow_soft':
                    conf=self.soft_conf(i,j,delta,warped,m,donor_mask,h,w)
                if method in ('flow_confident','flow_single'):
                    # Appearance agreement plus silhouette exclusion. Source-image
                    # tests supplement, rather than duplicate, flow cycle checks.
                    if self.source_images is None:raise RuntimeError('Source appearance unavailable')
                    images=F.interpolate(self.source_images.to(delta.device),size=(h,w),mode='bilinear',align_corners=False)
                    other,_=self.warp(images[j:j+1],i,j)
                    error=(images[i:i+1]-other).abs().mean(1,keepdim=True)
                    conf*= (error<.08).float()*(m[i:i+1]>.95)*(donor_mask>.95)
                    # Reject inconsistent edited residuals: preserve current detail
                    # instead of averaging incompatible target geometry.
                    disagreement=(warped-delta[:,:,i]).square().mean(1,keepdim=True).sqrt()
                    conf*= (disagreement<.75).float()
                self.stats['clean_accepted_sum']=self.stats.get('clean_accepted_sum',0.)+float((conf>.5).float().mean())
                self.stats['clean_accepted_count']=self.stats.get('clean_accepted_count',0)+1
                candidates.append(warped);confidence.append(conf)
            if not candidates:continue
            if method=='flow_single':
                # Selection depends only on fixed source correspondences. Reuse
                # the choice across denoising steps, avoiding donor switching.
                key=(i,h,w,str(delta.device))
                if key not in self.donor_choices:
                    static=[]
                    for j in (i-1,i+1):
                        if not 0<=j<f:continue
                        _,valid=self.warp(m[j:j+1],i,j)
                        images=F.interpolate(self.source_images.to(delta.device),size=(h,w),mode='bilinear',align_corners=False)
                        donor,_=self.warp(images[j:j+1],i,j)
                        static.append(valid*(1-(images[i:i+1]-donor).abs().mean(1,keepdim=True)))
                    self.donor_choices[key]=torch.stack(static,0).argmax(0)
                selected=self.donor_choices[key]
                value=torch.zeros_like(delta[:,:,i]);conf=torch.zeros_like(confidence[0])
                for j,(v,cw) in enumerate(zip(candidates,confidence)):
                    select=(selected==j).float();value+=v*select;conf+=cw*select
                update=conf*(value-delta[:,:,i])
            else:
                total=delta[:,:,i].clone();denom=torch.ones_like(confidence[0])
                g=math.exp(-.5/self.c['motion_sigma']**2)
                for v,cw in zip(candidates,confidence):total+=g*cw*v;denom+=g*cw
                update=total/denom-delta[:,:,i]
            result[:,:,i]+=self.c['motion_strength']*m[i:i+1]*update
        self.stats['latent_updates']+=1
        return (source.float()+result).to(edited)

    def soft_conf(self,i,j,delta,warped,m,donor_mask,h,w):
        """Per-pixel donor confidence as a product of smooth agreement terms (no hard accept/reject).

        cycle consistency x appearance agreement x residual agreement x soft masks. Each term is
        exp(-(error/tau)^2). Taus are untuned engineering defaults (motion_flow_threshold,
        motion_soft_tau_app, motion_soft_tau_dis)."""
        if self.source_images is None:raise RuntimeError('Source appearance unavailable')
        conf=self.soft_valid(i,j,h,w,delta.device)*donor_mask*m[i:i+1]
        images=F.interpolate(self.source_images.to(delta.device),size=(h,w),mode='bilinear',align_corners=False)
        other,_=self.warp(images[j:j+1],i,j)
        error=(images[i:i+1]-other).abs().mean(1,keepdim=True)
        conf=conf*torch.exp(-(error/self.c['motion_soft_tau_app']).square())
        disagreement=(warped-delta[:,:,i]).square().mean(1,keepdim=True).sqrt()
        return conf*torch.exp(-(disagreement/self.c['motion_soft_tau_dis']).square())

    def key_indices(self):
        k=int(self.c['motion_key_interval']);keys=list(range(0,self.frames,k))
        if keys[-1]!=self.frames-1:keys.append(self.frames-1)
        return keys

    def tokenflow(self,name,step,mode,source_tokens,y):
        """TokenFlow-style propagation of self-attention outputs (Geyer et al., 2023), simplified.

        Key frames keep the ordinary attention output. Every other frame takes the key-frame
        outputs gathered through nearest-neighbour fields computed on SOURCE tokens (same layer,
        same denoising step), interpolated by temporal distance between the two surrounding key
        frames. Applied at every self-attention layer and resolution. Unlike the paper, key frames
        use this pipeline's own context attention rather than joint extended attention."""
        f=self.frames;b,n,d=source_tokens.shape
        if mode=='source':
            self.source_features[name]=F.normalize(source_tokens[-f:].detach().float(),dim=-1)
            return y
        if mode!='edit' or name not in self.source_features:return y
        src=self.source_features[name];keys=self.key_indices();s=self.tokenflow_settings()[0]
        out=y.reshape(b//f,f,n,-1);original=out.clone()
        for i in range(f):
            if i in keys:continue
            a=max(k for k in keys if k<i);c=min(k for k in keys if k>i)
            wa=(c-i)/(c-a);value=0.
            for j,w in ((a,wa),(c,1-wa)):
                index=(src[i]@src[j].T).argmax(-1)
                value=value+w*original[:,j,index].float()
            out[:,i]=((1-s)*original[:,i].float()+s*value).to(y)
        self.stats['feature_updates']+=1
        return out.reshape_as(y)

    def attn_geom(self,i,j,h,device):
        """Nearest-neighbour index map i->j on an h x h token grid, flow validity and receiver confidence."""
        key=('attn_geom',i,j,h,str(device))
        if key in self.grids:return self.grids[key]
        grid,valid=self.geometry(i,j,h,h,device)
        px=((grid[0,...,0]+1)*h/2-.5).round().clamp(0,h-1).long();py=((grid[0,...,1]+1)*h/2-.5).round().clamp(0,h-1).long()
        donor_mask,_=self.warp(self.mask(h,h,device)[j:j+1],i,j)
        valid=valid.flatten().float()
        self.grids[key]=((py*h+px).flatten(),valid,valid*donor_mask.flatten().float())
        return self.grids[key]

    def blend_self_maps(self,own,h):
        """own: F,H,N,N own-frame self-attention probabilities (rows = queries). Pairwise flow-consistent blend:
        A_i(p,q) <- A_i(p,q) + lam*mask(p) * sum_j c_j (T_j(p,q) - A_i(p,q)) / (1 + sum_j c_j),
        T_j(p,q) = neighbour j's probability at (u(p),u(q)), rescaled so each row keeps the mass that frame i
        puts on the key positions the flow can vouch for. Rows therefore keep their total own-block mass."""
        f=self.frames;n=h*h;lam=self.attn_settings()[1];dev=own.device;out=own.clone()
        m=self.mask(h,h,dev).flatten(1)
        for i in range(f):
            a=own[i].float();num=torch.zeros_like(a);den=torch.ones(a.shape[0],n,1,device=dev)
            for j in (i-1,i+1):
                if not 0<=j<f:continue
                idx,cq,cp=self.attn_geom(i,j,h,dev)
                b=own[j].float();b=b/b.sum(-1,keepdim=True).clamp_min(1e-9)
                w=b.index_select(1,idx).index_select(2,idx)*cq[None,None,:]
                s=w.sum(-1,keepdim=True);ok=(s>1e-6).float()
                mass=(a*cq[None,None,:]).sum(-1,keepdim=True)
                target=torch.where(cq[None,None,:]>0,mass*w/s.clamp_min(1e-9),a)
                weight=cp[None,:,None]*ok
                num+=weight*(target-a);den=den+weight
            out[i]=(a+lam*m[i][None,:,None]*num/den).to(out.dtype)
        return out

    def blend_cross_maps(self,probs,h):
        """probs: F,H,N,T cross-attention probabilities. A_i(p,t) <- blend with neighbour's A_j(u(p),t)."""
        f=self.frames;lam=self.attn_settings()[1];dev=probs.device;out=probs.clone();m=self.mask(h,h,dev).flatten(1)
        for i in range(f):
            a=probs[i].float();num=torch.zeros_like(a);den=torch.ones(a.shape[0],a.shape[1],1,device=dev)
            for j in (i-1,i+1):
                if not 0<=j<f:continue
                idx,_,cp=self.attn_geom(i,j,h,dev)
                weight=cp[None,:,None];num+=weight*(probs[j].float().index_select(1,idx)-a);den=den+weight
            out[i]=(a+lam*m[i][None,:,None]*num/den).to(out.dtype)
        return out

    def attnmap(self,name,recorder,q,k,v,key_mask,cross,scale,chunk):
        """Conditional-branch attention with flow-blended probability maps (after any source-map fusion).
        q: F,H,N,D; k,v: F,H,K,D; for self-attention the first N keys are the frame's own tokens."""
        f,heads,n,d=q.shape;h=math.isqrt(n);kind=self.attn_settings()[0]
        blend=kind=='both' or (kind=='cross')==cross
        wants=recorder.wants_image(cross);keys=k.shape[2]
        probs_all=torch.empty(f,heads,n,keys,device=q.device,dtype=v.dtype) if cross else None
        own=None if cross else torch.empty(f,heads,n,n,device=q.device,dtype=v.dtype)
        y=torch.empty_like(q)
        for start in range(0,n,chunk):
            stop=min(n,start+chunk)
            scores=(q[:,:,start:stop].float()@k.transpose(-1,-2).float())*scale
            if key_mask is not None:scores=scores.masked_fill(~key_mask,float('-inf'))
            probs=scores.softmax(-1).to(v.dtype)
            if wants:probs=recorder.image(f'{name}/q{start:05d}',probs,cross,f,start,n)
            if cross:probs_all[:,:,start:stop]=probs
            else:
                own[:,:,start:stop]=probs[...,:n]
                y[:,:,start:stop]=probs[...,n:]@v[:,:,n:]  # context blocks stay as they are
        if cross:
            if blend:probs_all=self.blend_cross_maps(probs_all,h)
            y=probs_all@v
        else:
            if blend:own=self.blend_self_maps(own,h)
            y=y+own@v[:,:,:n]
        self.stats['attention_updates']+=1
        return y

    def attention(self,q,k,v,base,heads,scale):
        # All tensors B*F,N,C except base B*F,H,N,D. Preserve CFG/video groups.
        b,n,d=q.shape;f=self.frames;g=b//f;h=int(math.isqrt(n))
        if h*h!=n:return base
        m=self.mask(h,h,q.device);out=base.clone()
        q=q.reshape(g,f,n,heads,d//heads).permute(0,1,3,2,4)
        def spatial(x):return x.reshape(g,f,h,h,d).permute(0,1,4,2,3)
        ks,vs=spatial(k),spatial(v)
        for i in range(f):
            scores=[];values=[]
            for j in self.neighbors(i):
                wk,valid=self.warp(ks[:,j],i,j);wv,_=self.warp(vs[:,j],i,j)
                donor_mask,_=self.warp(m[j:j+1],i,j)
                conf=valid*donor_mask if i!=j else torch.ones_like(valid)
                wk=wk.flatten(2).transpose(1,2).reshape(g,n,heads,d//heads).permute(0,2,1,3)
                wv=wv.flatten(2).transpose(1,2).reshape(g,n,heads,d//heads).permute(0,2,1,3)
                score=(q[:,i].float()*wk.float()).sum(-1)*scale
                score+=conf.flatten(2).clamp_min(1e-8).log()
                score=score.masked_fill(conf.flatten(2)==0,float('-inf'))
                scores.append(score);values.append(wv.float())
            prob=torch.stack(scores,-1).softmax(-1)
            aligned=(prob[...,None]*torch.stack(values,-2)).sum(-2)
            received=m[i].flatten()[None,None,:,None]
            view=out.reshape(g,f,heads,n,d//heads)
            view[:,i]=(view[:,i].float()+self.c['motion_strength']*received*(aligned-view[:,i].float())).to(out)
        self.stats['attention_updates']+=1
        return out

    def features(self,name,step,mode,source_q,y):
        f=self.frames;b,n,d=source_q.shape
        if n>256 or n<16 or 'up_blocks' not in name:return y
        if mode=='source':
            self.source_features[name]=F.normalize(source_q[-f:].detach().float(),dim=-1)
            return y
        if mode!='edit' or name not in self.source_features:return y
        src=self.source_features[name];out=y.reshape(b//f,f,n,-1).clone();original=out.clone()
        mask=self.mask(math.isqrt(n),math.isqrt(n),y.device).flatten(1)
        for i in range(f):
            total=original[:,i].float().clone();denom=torch.ones(1,n,1,device=y.device)
            for j in self.neighbors(i):
                if i==j:continue
                sim=src[i]@src[j].T
                score,index=sim.max(-1);reverse=sim.argmax(0)
                valid=(reverse[index]==torch.arange(n,device=y.device))&(score>self.c['motion_feature_threshold'])
                conf=(valid.float()*mask[i]*mask[j,index])[None,:,None]
                total+=conf*original[:,j,index].float();denom+=conf
                self.stats['feature_valid_sum']+=float(valid.float().mean());self.stats['feature_valid_count']+=1
            out[:,i]=(original[:,i].float()+self.c['motion_strength']*mask[i][None,:,None]*(total/denom-original[:,i].float())).to(y)
        self.stats['feature_updates']+=1
        return out.reshape_as(y)
