"""Compact moments and conditional integer allocation without a target-identity input."""
import math
import torch
import torch.nn.functional as F


def psqrt(c):
    e,v = torch.linalg.eigh((c+c.mT)*.5)
    return (v * e.clamp_min(0).sqrt().unsqueeze(-2)) @ v.mT


def histogram(x, cuts):
    """Each of the final channels has its own ordered cutoffs."""
    ix = (x[...,None] > cuts).long().sum(-1)
    return F.one_hot(ix, cuts.shape[-1]+1).double().mean(1)


def sparse_inverse(obs, w, noise):
    """Exact posterior on zero, singleton and distinct two-gene supports within a block.

    In projected noise units the slab is normal with variance 36. The null, one-
    and two-event priors have odds 1, 1/3000, (1/3000)^2 per support. Complete
    the unsampled subspace with the posterior and use least squares in row space.
    """
    g = w.T@w
    u = (obs/noise)@w
    a = g.diagonal()+1/36.
    invdet = 1./(a[:,None]*a[None,:]-g.square())
    diag = torch.eye(len(g),dtype=torch.bool,device=w.device)
    b = -math.log(3000.)-.5*(36*a).log()
    m = u/a
    single = b+.5*m*u
    # One block seen twice in opposite orders is counted once in the normalizer.
    mp = (u[..., :,None]*a - u[...,None,:]*g)*invdet
    energy = mp*u[..., :,None]
    pair = (b[:,None]+b[None,:]+.5*((invdet*a[:,None]*a).log()+energy+energy.mT))
    pair = pair.masked_fill(diag,-torch.inf)
    shift = torch.maximum(single.amax(-1),pair.amax((-2,-1))).clamp_min(0)
    p = torch.exp(single-shift[...,None])
    q = torch.exp(pair-shift[...,None,None])
    z = torch.exp(-shift)+p.sum(-1)+.5*q.sum((-2,-1))
    post = noise*(p*m+(q*mp).sum(-1))/z[...,None]
    return obs@w + post - post@g


class CompactCounts:
    """The fitted fitting-set tensor dictionary is the only fixed decoder state."""
    def __init__(self,state):
        self.state=state
        for k,v in state.items():
            setattr(self,k,v)
        self.genes=len(self.avg)
        self.blocks=len(self.order)//64
        self.sizes=[96,self.blocks*len(self.w),2,2*len(self.hv),32,128,36,40*8,40,16*17]

    def standard(self,x):
        return (x-self.avg)/self.scale

    def cell_features(self,x):
        depth=x.sum(-1,keepdim=True)
        rate=x.double()*(1e4/depth.double())
        s=self.standard(rate)
        pc=s@self.axes[:,:48]
        comp=s@self.marker
        return rate,s,depth.double(),pc,comp

    def raw(self,x):
        rate,s,depth,pc,comp=self.cell_features(x)
        mean=s.mean(1)
        coords=mean@self.axes
        rest=mean-coords@self.axes.T
        ordered=F.pad(rest,(0,len(self.order)-self.genes))[:,self.order]
        groups=ordered.view(len(x),self.blocks,64)@self.w.T
        hv=rate[:,:,self.hv]
        global_stats=torch.cat([depth.log1p().mean(1),(x>0).double().mean((1,2))[:,None]],1)
        centered=pc-pc.mean(1,keepdim=True)
        core,tail=centered[:,:,:8],centered[:,:,8:]
        n=pc.shape[1]
        cov=core.mT @ core / n
        # Ridge makes regression continuous even for a constant population.
        coef=torch.linalg.solve(cov+1e-5*torch.eye(8,device=x.device,dtype=cov.dtype),core.mT@tail/n)
        residual=(tail-core@coef).square().mean(1)
        center=F.normalize(pc,dim=-1,eps=1e-8)@self.centers.T
        weights=(center*8).softmax(-1)
        local=torch.cat([weights.mean(1)[:,:,None],weights.mT@core/n,weights.mT@core.square()/n],-1)
        i,j=torch.triu_indices(8,8,device=x.device)
        parts=[coords,groups,global_stats,torch.cat([(hv>0).double().mean(1), hv.square().mean(1)],1),
               histogram(depth.log1p(),self.depth_cuts).sqrt(),
               histogram(comp,self.comp_cuts).sqrt(),psqrt(cov)[:,i,j],coef,residual,local]
        return torch.cat([q.flatten(1) for q in parts],1)

    def encode(self,x):
        return (self.raw(x)-self.location)/self.spread

    def read(self,code):
        coords,obs,global_stats,hv,hist,composition,half,coef,residual,local=torch.split(
            code*self.spread+self.location,self.sizes,dim=1)
        obs=obs.reshape(len(code),self.blocks,-1)
        residual_mean=sparse_inverse(obs,self.w,self.noise).flatten(1)
        rem=torch.empty_like(residual_mean)
        rem[:,self.order]=residual_mean
        rem=rem[:,:self.genes]
        mean=coords@self.axes.T+rem-(rem@self.axes)@self.axes.T
        rate=(mean*self.scale+self.avg).clamp_min(1e-9)
        rate=1e4*rate/rate.sum(1,keepdim=True)
        i,j=torch.triu_indices(8,8,device=code.device)
        root=half.new_zeros((len(code),8,8))
        root[:,i,j]=root[:,j,i]=half
        return (rate,global_stats,hv,hist.square(),composition.square().reshape(len(code),8,16),
                root,coef.reshape(len(code),8,40),residual.clamp_min(0),local.reshape(len(code),16,17))

    def generate_rates(self,rate,hv,root,coef,res,local,n,generator):
        b=len(rate)
        z=torch.randn(n,48+len(self.hv),dtype=rate.dtype,device=rate.device,generator=generator)
        u=torch.rand(n,dtype=rate.dtype,device=rate.device,generator=generator)
        mass=local[:,:,0].clamp_min(0)
        cdf=(mass/mass.sum(-1,keepdim=True)).cumsum(1)
        cluster=(u[None,:,None]>cdf[:,None]).sum(-1).clamp_max(15)
        draw=local[torch.arange(b,device=rate.device)[:,None],cluster]
        center=draw[:,:,1:9]/draw[:,:,:1].clamp_min(1e-15)
        sd=(draw[:,:,9:]/draw[:,:,:1].clamp_min(1e-15)-center.square()).clamp_min(0).sqrt()
        core=center+sd*z[:,:8]
        core=core-core.mean(1,keepdim=True)
        eye=torch.eye(8,device=rate.device,dtype=rate.dtype)
        cov=core.mT@core/n
        core=core@torch.linalg.solve(psqrt(cov)+1e-6*eye,root)
        tail=core@coef+z[None,:,8:48]*res[:,None,:].sqrt()
        fluct=(torch.cat([core,tail],2)@self.axes[:,:48].T)*self.scale
        # Approximate multiplicative heterogeneity in rate space with finite moments.
        logw=(fluct/(rate[:,None]+.12)).clamp(-3.,3.)
        seen,second=hv.chunk(2,1)
        center_rate=rate[:,self.hv]
        cv2=(second/(center_rate.square()+1e-7)-1).clamp_min(0)
        # Discount the shot noise expected at the control depth.
        sigma=(cv2-1e4/(self.ntc_depth*center_rate+1e-5)).clamp(0,5).log1p().sqrt()
        logw[:,:,self.hv]+=z[None,:,48:]*sigma[:,None]*(1-seen[:,None]).clamp(0,1)
        p=logw.exp()
        p=p/p.mean(1,keepdim=True)*rate[:,None]
        return p/p.sum(2,keepdim=True)

    def initial_counts(self,p,depth,gen):
        """One common uniform random stream per cell across all candidate conditions."""
        b,n,g=p.shape
        cdf=p.cumsum(-1).contiguous()
        cdf[:,:,-1]=1.
        counts=torch.zeros_like(p)
        cap=int(depth.max())
        for offset in range(0,cap,1024):
            # The stream is generated in fixed-width chunks even for shorter exposures.
            u=torch.rand((n,1024),device=p.device,dtype=p.dtype,generator=gen)
            active=(torch.arange(1024,device=p.device)+offset)<depth[...,None]
            ix=torch.searchsorted(cdf,u.expand(b,-1,-1).contiguous(),right=True)
            counts.scatter_add_(2,ix,active.to(p))
        return counts

    def exchange(self,y,depth,root,coef,res,comp,seed,rounds=32):
        """Propose disjoint 2x2 switches; accept a block only if the exact loss decreases."""
        gen=torch.Generator(device=y.device).manual_seed(int(seed)^181978)
        b,n,g=y.shape
        idx=torch.arange(b,device=y.device)[:,None]
        _,_,_,pc,mark=self.cell_features(y)
        both=torch.cat([pc,mark],2)
        axes=torch.cat([self.axes[:,:48],self.marker],1)/self.scale[:,None]
        eye=torch.eye(8,dtype=y.dtype,device=y.device).expand(b,-1,-1)
        a=torch.cat([eye,coef],2)
        target=a.mT@root@root@a+torch.diag_embed(F.pad(res,(8,0)))
        denom=target.diagonal(dim1=1,dim2=2).mean(1).square().clamp_min(.01)
        def score(v):
            p=v[:,:,:48]
            p=p-p.mean(1,keepdim=True)
            cov=p.mT@p/n
            h=histogram(v[:,:,48:],self.comp_cuts)
            return ((cov-target).square().mean((1,2))/denom+(h-comp).square().mean((1,2)))
        initial=score(both)
        best=initial.clone()
        successes=torch.zeros_like(best)
        recent=torch.zeros_like(best)
        base_columns=y.sum(1)
        # Uniform among occupied genes. Recompute after each accepted proposal.
        # The first (random) nonzero choice can always donate one unit.
        occupied=(y>0).int().cumsum(2,dtype=torch.int32)
        for t in range(rounds):
            rows=torch.randperm(n,device=y.device,generator=gen)
            l,r=rows[:n//2],rows[n//2:2*(n//2)]
            uv=torch.rand(n,device=y.device,dtype=y.dtype,generator=gen)
            goal=(uv*occupied[:,:,-1]).floor().int()[...,None]
            donor=torch.searchsorted(occupied,goal.contiguous(),right=True).squeeze(-1)
            gl,gr=donor[:,l],donor[:,r]
            change=1e4*(axes[gr]-axes[gl])
            candidate=both.clone()
            candidate[:,l]+=change/depth[:,l,None]
            candidate[:,r]-=change/depth[:,r,None]
            cost=score(candidate)
            accept=(cost < best-1e-12) & (recent < 8)
            recent=torch.where(accept,0.,recent+1.)
            if recent.min() >= 8:
                break
            if accept.any():
                step=accept[:,None].to(y)
                y[idx,l,gl]-=step
                y[idx,r,gr]-=step
                y[idx,l,gr]+=step
                y[idx,r,gl]+=step
                occupied=(y>0).int().cumsum(2,dtype=torch.int32)
                successes+=step[:,0]
                both=torch.where(accept[:,None,None],candidate,both)
                best=torch.where(accept,cost,best)
        if not (torch.equal(y.sum(1),base_columns) and torch.equal(y.sum(2),depth.double())):
            raise ValueError('Nonconservative switch')
        return y,torch.stack([initial,best,successes],1)

    def decode(self,code,n,seed,audit=False):
        gen=torch.Generator(device=code.device).manual_seed(int(seed))
        rate,glob,hv,hist,comp,root,coef,res,local=self.read(code)
        u=torch.rand(n,device=code.device,dtype=code.dtype,generator=gen)
        cdf=(hist/hist.sum(1,keepdim=True)).cumsum(1)
        chosen=(u[None,:,None]>cdf[:,None]).sum(-1).clamp(max=31)
        # Center bin representatives on the encoded mean log-depth before sampling.
        shift=glob[:,0]-(hist*self.depth_levels).sum(1)
        depth=(self.depth_levels[chosen]+shift[:,None]).expm1().round().clamp_min(1).long()
        rates=self.generate_rates(rate,hv,root,coef,res,local,n,gen)
        y=self.initial_counts(rates,depth,gen)
        out,report=self.exchange(y,depth,root,coef,res,comp,seed)
        return (out,report) if audit else out
