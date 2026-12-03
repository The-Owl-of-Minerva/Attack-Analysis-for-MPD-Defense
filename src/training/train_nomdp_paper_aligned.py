from __future__ import annotations
import argparse, logging, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.framework.dataset import get_loaders
from src.framework.models import get_model
from src.framework.my_node import MyBaseNode, MyLIFNode, TriangleGrad
from src.framework.tdbn import ThresholdDependentBatchNorm2d
from src.framework.utils import cifar10_mean, cifar10_std, evaluate_standard, get_norm_stat

logger = logging.getLogger('nompd_trainer')

def get_args():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--dataset',default='cifar10',choices=['cifar10','cifar100'])
    p.add_argument('--network',required=True,choices=['VGG11','WRN16'])
    p.add_argument('--data_dir',default='./data'); p.add_argument('--batch_size',default=64,type=int)
    p.add_argument('--epochs',default=300,type=int); p.add_argument('--device_ids',default=[0],type=int,nargs='+')
    p.add_argument('--worker',default=4,type=int); p.add_argument('--lr',default=0.1,type=float)
    p.add_argument('--momentum',default=0.9,type=float); p.add_argument('--weight_decay',default=5e-4,type=float)
    p.add_argument('--time_step',default=4,type=int); p.add_argument('--encoder',default='dir',choices=['dir','poi'])
    p.add_argument('--v_threshold',default=1.0,type=float); p.add_argument('--tau',default=1.0,type=float)
    p.add_argument('--sg_gamma',default=1.0,type=float); p.add_argument('--tdbn_alpha',default=1.0,type=float)
    p.add_argument('--wrn_widen_factor',default=4,type=int); p.add_argument('--wrn_dropout',default=0.0,type=float)
    p.add_argument('--vgg_dropout',default=0.0,type=float)
    p.add_argument('--adv_training',action='store_true'); p.add_argument('--eps',default=2.0,type=float)
    p.add_argument('--alpha',default=None,type=float); p.add_argument('--pgd_iters',default=2,type=int)
    p.add_argument('--seed',default=3142,type=int)
    p.add_argument('--deterministic',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--save_dir',required=True); p.add_argument('--resume',default=None)
    p.add_argument('--log_every',default=50,type=int)
    return p.parse_args()

def validate_args(a):
    for k in ['batch_size','epochs','time_step','lr','v_threshold','tau','sg_gamma','tdbn_alpha']:
        if getattr(a,k)<=0: raise ValueError(f'{k} must be positive')
    if a.network=='WRN16' and a.wrn_widen_factor!=4: raise ValueError('Controlled experiment fixes WRN16 to WRN-16-4')
    if a.adv_training:
        if abs(a.eps-2.0)>1e-12: raise ValueError('Controlled AT fixes eps=2/255')
        if a.pgd_iters!=2: raise ValueError('Controlled AT fixes k=2')
        if a.alpha is not None and a.alpha<=0: raise ValueError('alpha must be positive')

def seed_everything(seed,det):
    random.seed(seed); os.environ['PYTHONHASHSEED']=str(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=not det; torch.backends.cudnn.deterministic=det

def get_device(a):
    if torch.cuda.is_available() and a.device_ids:
        if len(a.device_ids)!=1: raise RuntimeError('Use one GPU per process')
        return torch.device(f'cuda:{a.device_ids[0]}')
    a.device_ids=[]; return torch.device('cpu')

def unwrap(m): return m.module if hasattr(m,'module') else m

def reset_snn_state(model):
    for m in model.modules():
        if isinstance(m,MyBaseNode): m.n_reset()

def configure_logging(save_dir):
    save_dir.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(format='[%(asctime)s] - %(message)s',datefmt='%Y/%m/%d %H:%M:%S',level=logging.INFO,
        handlers=[logging.FileHandler(save_dir/'output_nomdp.log',mode='a',encoding='utf-8'),logging.StreamHandler()],force=True)

def atomic_save(payload,path):
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(payload,tmp); os.replace(tmp,path)

def align_prefix(sd,target_keys):
    s=list(sd); t=list(target_keys)
    if not s or not t: return sd
    a=s[0].startswith('module.'); b=t[0].startswith('module.')
    if a and not b: return {k.removeprefix('module.'):v for k,v in sd.items()}
    if b and not a: return {f'module.{k}':v for k,v in sd.items()}
    return sd

def validate_model_configuration(model,args):
    nodes=[(n,m) for n,m in model.named_modules() if isinstance(m,MyBaseNode)]
    tdbn=[(n,m) for n,m in model.named_modules() if isinstance(m,ThresholdDependentBatchNorm2d)]
    if not nodes: raise RuntimeError('No spiking nodes found')
    if not tdbn: raise RuntimeError('No tdBN layer found')
    for n,node in nodes:
        th=float(node.get_thres().detach().cpu())
        if abs(th-args.v_threshold)>1e-6: raise RuntimeError(f'{n}: threshold={th}')
        if isinstance(node,MyLIFNode):
            tau=float(node.w.detach().cpu())
            if abs(tau-args.tau)>1e-6: raise RuntimeError(f'{n}: tau={tau}')
        if not isinstance(node.act_fun,TriangleGrad): raise RuntimeError(f'{n}: SG={type(node.act_fun).__name__}, expected TriangleGrad')
    logger.info('Model check passed: nodes=%d tdBN=%d',len(nodes),len(tdbn))

def build_at_tensors(args,device):
    _,std,upper,lower=get_norm_stat(cifar10_mean,cifar10_std)
    if args.alpha is None:
        args.alpha=args.eps/args.pgd_iters; args.alpha_source='implementation_choice_eps_div_k'
    else: args.alpha_source='user_explicit'
    eps=((args.eps/255.0)/std).to(device); alpha=((args.alpha/255.0)/std).to(device)
    return eps,alpha,lower,upper

def clamp_tensor(x,lo,hi): return torch.max(torch.min(x,hi),lo)

def pgd_at_snn_safe(model,images,labels,eps,attack_alpha,steps,lower,upper):
    was_training=model.training; model.eval()
    try:
        delta=torch.zeros_like(images)
        for c in range(delta.shape[1]):
            r=float(eps[c,0,0].item()); delta[:,c].uniform_(-r,r)
        delta=clamp_tensor(delta,lower.to(images.device)-images,upper.to(images.device)-images).detach()
        for _ in range(steps):
            reset_snn_state(model); delta.requires_grad_(True)
            out=model(images+delta); logits=out.mean(1) if out.dim()==3 else out
            loss=F.cross_entropy(logits,labels)
            grad=torch.autograd.grad(loss,delta,only_inputs=True,retain_graph=False,create_graph=False)[0]
            with torch.no_grad():
                delta=delta+attack_alpha*grad.sign(); delta=clamp_tensor(delta,-eps,eps)
                delta=clamp_tensor(delta,lower.to(images.device)-images,upper.to(images.device)-images)
            delta=delta.detach()
        return (images+delta).detach()
    finally:
        reset_snn_state(model); model.train(was_training)

def main():
    args=get_args(); validate_args(args); seed_everything(args.seed,args.deterministic); device=get_device(args)
    args.num_classes=10 if args.dataset=='cifar10' else 100; args.node_type='LIF'; args.train_sg='triangle'
    save_dir=Path('./ckpt')/args.dataset/args.network/args.save_dir
    if args.resume is None:
        existing=[p for p in [save_dir/'checkpoint_latest.pth',save_dir/'weight_c.pth',save_dir/'weight_final.pth'] if p.exists()]
        if existing: raise FileExistsError(f'Refusing overwrite: {existing}. Use --resume auto or new save_dir')
    configure_logging(save_dir)
    regime='noMPD_AT_PAPER_EPS2_K2' if args.adv_training else 'noMPD_noAT'
    logger.info('Arguments: %s',vars(args)); logger.info('Training regime: %s',regime); logger.info('Checkpoint: %s',save_dir.resolve())
    train_loader,test_loader,_=get_loaders(args.data_dir,args.batch_size,dataset=args.dataset,worker=args.worker,norm=True)
    model=get_model(args,device,MyLIFNode,normalization=None); model=nn.DataParallel(model,device_ids=args.device_ids) if args.device_ids else nn.DataParallel(model); model.to(device)
    unwrap(model).set_backpropagation('bptt',device=device,alpha=args.sg_gamma,SG='triangle'); validate_model_configuration(model,args)
    criterion=nn.CrossEntropyLoss().to(device); optimizer=torch.optim.SGD(model.parameters(),lr=args.lr,momentum=args.momentum,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    eps=attack_alpha=lower=upper=None
    if args.adv_training:
        eps,attack_alpha,lower,upper=build_at_tensors(args,device)
        logger.info('AT resolved: eps=%.3f/255 alpha=%.3f/255 steps=%d source=%s',args.eps,args.alpha,args.pgd_iters,args.alpha_source)
    start_epoch=0; best_clean_acc=0.0
    if args.resume:
        rp=save_dir/'checkpoint_latest.pth' if str(args.resume).lower()=='auto' else Path(args.resume)
        if not rp.is_file(): raise FileNotFoundError(rp)
        ckpt=torch.load(rp,map_location=device,weights_only=False); saved=ckpt.get('args',{})
        for key in ['dataset','network','time_step','encoder','v_threshold','tau','sg_gamma','tdbn_alpha','wrn_widen_factor','adv_training','eps','alpha','pgd_iters']:
            if key in saved and saved[key]!=getattr(args,key): raise ValueError(f'Resume mismatch {key}: {saved[key]} vs {getattr(args,key)}')
        state=align_prefix(ckpt['model_state_dict'],model.state_dict().keys()); model.load_state_dict(state,strict=True)
        optimizer.load_state_dict(ckpt['optimizer_state_dict']); scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch=int(ckpt['epoch'])+1; best_clean_acc=float(ckpt.get('best_clean_acc',0.0)); logger.info('Resumed %s; next epoch=%d',rp,start_epoch+1)
    started=time.time()
    for epoch in range(start_epoch,args.epochs):
        model.train(); loss_sum=0.0; correct=count=0
        for batch_idx,(images,labels) in enumerate(train_loader):
            images=images.to(device,non_blocking=True); labels=labels.to(device,non_blocking=True); optimizer.zero_grad(set_to_none=True)
            if args.adv_training:
                training_images=pgd_at_snn_safe(model,images,labels,eps,attack_alpha,args.pgd_iters,lower,upper); optimizer.zero_grad(set_to_none=True)
            else: training_images=images
            reset_snn_state(model); outputs=model(training_images)
            if outputs.dim()!=3: raise RuntimeError(f'Expected [B,T,C], got {tuple(outputs.shape)}')
            mean_logits=outputs.mean(1); loss=criterion(mean_logits,labels)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss epoch={epoch} batch={batch_idx}')
            loss.backward(); optimizer.step(); b=labels.size(0); loss_sum+=float(loss.detach())*b; correct+=int((mean_logits.argmax(1)==labels).sum()); count+=b
            if batch_idx%args.log_every==0: logger.info('Epoch %d/%d batch %d/%d regime=%s CE=%.5f acc=%.4f',epoch+1,args.epochs,batch_idx,len(train_loader),regime,loss_sum/max(count,1),correct/max(count,1))
        scheduler.step(); clean_loss,clean_acc=evaluate_standard(test_loader,model,device)
        logger.info('Epoch %d/%d regime=%s train_CE=%.5f train_acc=%.4f clean_loss=%.5f clean_acc=%.4f lr=%.6g',epoch+1,args.epochs,regime,loss_sum/count,correct/count,clean_loss,clean_acc,scheduler.get_last_lr()[0])
        if clean_acc>best_clean_acc:
            best_clean_acc=clean_acc; atomic_save(model.state_dict(),save_dir/'weight_c.pth'); logger.info('New best clean accuracy: %.4f',best_clean_acc)
        atomic_save({'epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict(),'best_clean_acc':best_clean_acc,'current_clean_acc':clean_acc,'training_regime':regime,'method':'noMPD','args':vars(args)},save_dir/'checkpoint_latest.pth')
    atomic_save(model.state_dict(),save_dir/'weight_final.pth'); logger.info('Training complete in %.2f hours; regime=%s best clean acc=%.4f',(time.time()-started)/3600.0,regime,best_clean_acc)

if __name__=='__main__': main()
