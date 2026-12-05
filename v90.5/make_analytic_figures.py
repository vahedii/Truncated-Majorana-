import os, numpy as np, matplotlib.pyplot as plt
import mpmath as mp
out='fig'; os.makedirs(out,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.labelsize':10,'legend.fontsize':8,'figure.dpi':150})
def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(out,name),format='pdf',bbox_inches='tight'); plt.close()
# Setup schematic
fig,ax=plt.subplots(figsize=(8,2.7)); ax.set_xlim(0,10); ax.set_ylim(0,3); ax.axis('off')
ax.annotate('',xy=(3,2.15),xytext=(.6,2.15),arrowprops=dict(arrowstyle='->',lw=1.7)); ax.annotate('',xy=(3,.8),xytext=(.6,.8),arrowprops=dict(arrowstyle='->',lw=1.7))
ax.text(.65,2.35,r'$\chi_R^{\rm in}$',ha='left'); ax.text(.65,1.0,r'$\chi_L^{\rm in}$',ha='left')
ax.add_patch(plt.Circle((4,1.48),.58,fill=False,lw=1.6)); ax.text(4,1.48,r'$S(t)=R[\theta(t)]$',ha='center',va='center',fontsize=9)
ax.annotate('',xy=(3.45,1.95),xytext=(3,2.15),arrowprops=dict(arrowstyle='->',lw=1.3)); ax.annotate('',xy=(3.45,1.0),xytext=(3,.8),arrowprops=dict(arrowstyle='->',lw=1.3))
ax.annotate('',xy=(9.3,2.15),xytext=(4.58,1.8),arrowprops=dict(arrowstyle='->',lw=1.7)); ax.annotate('',xy=(9.3,.8),xytext=(4.58,1.15),arrowprops=dict(arrowstyle='->',lw=1.7))
ax.text(8,2.35,r'$\chi_R^{\rm out}$',ha='left'); ax.text(8,1.0,r'$\chi_L^{\rm out}$',ha='left'); ax.text(6.7,1.48,'time-dependent channel mixing',ha='center',va='center',fontsize=8); ax.text(4,.18,'The shutter changes channel composition; it does not cut space.',ha='center',fontsize=9); save('fig_setup.pdf')
# Profile and exact finite-angle form factor
delta=-np.pi/2; theta0=np.pi/2; t=np.linspace(-5,5,500); q=np.linspace(0,8,300); a=q/2
Q=np.ones_like(q); nz=q!=0; Q[nz]=np.pi*q[nz]/(2*np.sinh(np.pi*q[nz]/2)); gp=np.array([1j*delta*np.exp(1j*theta0)*Q[j]*complex(mp.hyp1f1(1+1j*a[j],2,1j*delta)) for j in range(len(q))])
fig,axs=plt.subplots(1,2,figsize=(8,3)); axs[0].plot(t,theta0+delta*(1+np.tanh(t))/2); axs[0].set_xlabel(r'$t/\tau$'); axs[0].set_ylabel(r'$\theta(t)$'); axs[0].set_title('Tanh switching edge'); axs[1].plot(q,np.abs(gp)/abs(delta),label=r'$|g_+(q)|/|\Delta\theta|$'); axs[1].plot(q,Q,'--',label=r'$Q(q\tau)$ (linearized factor)'); axs[1].set_xlabel(r'$q\tau$'); axs[1].set_ylabel('normalized form factor'); axs[1].legend(frameon=False); axs[1].set_title('Finite-angle form factor'); save('fig_profile_kernel.pdf')
# Spectrum
k=np.linspace(-2.5,2.5,600); fig,ax=plt.subplots(figsize=(5.8,3.3))
for d in [np.pi/4,np.pi/2,np.pi]: ax.plot(k,np.sin(d/2)**2/np.cosh(np.pi*k)**2,label=fr'$\Delta\theta={d:.2f}$')
ax.set_xlabel(r'Mellin momentum $k$'); ax.set_ylabel(r'$\sigma(k)$'); ax.legend(frameon=False); ax.set_title('Scale-invariant pair-slot spectrum'); save('fig_spectrum.pdf')
# Cumulants
d=np.linspace(0,np.pi,300); s2=np.sin(d/2)**2; k1=s2/np.pi**2; k2=(s2-2*s2**2/3)/np.pi**2; k3=(s2-2*s2**2+16*s2**3/15)/np.pi**2
fig,ax=plt.subplots(figsize=(5.8,3.3)); ax.plot(d,k1,label=r'$\kappa_1/L$'); ax.plot(d,k2,label=r'$\kappa_2/L$'); ax.plot(d,k3,label=r'$\kappa_3/L$'); ax.set_xlabel(r'$\Delta\theta$'); ax.set_ylabel('cumulant density'); ax.legend(frameon=False); ax.set_title('Analytic pair cumulant densities'); save('fig_cumulants.pdf')
# CGF and entropy
xx=np.linspace(-8,2,400); fig,ax=plt.subplots(figsize=(5.8,3.3))
for d0 in [np.pi/4,np.pi/2,3*np.pi/4,np.pi]:
 s=np.sin(d0/2); z=s*np.sqrt(1-np.exp(xx.astype(complex))); phi=-(np.arcsin(z)**2).real/np.pi**2; ax.plot(xx,phi,label=fr'$\Delta\theta={d0:.2f}$')
ax.set_xlabel('counting field $x$'); ax.set_ylabel(r'$\Phi(x)$'); ax.legend(frameon=False); ax.set_title('Pair generating function'); save('fig_cgf.pdf')
def hb(p):
 p=np.clip(p,1e-300,1-1e-15); return -p*np.log(p)-(1-p)*np.log1p(-p)
dd=np.linspace(0,np.pi,180); kk=np.linspace(-12,12,5001); cs=[]
for d0 in dd: cs.append(np.trapezoid(hb(np.sin(d0/2)**2/np.cosh(np.pi*kk)**2),kk)/(2*np.pi))
fig,ax=plt.subplots(figsize=(5.8,3.3)); ax.plot(dd,cs); ax.set_xlabel(r'$\Delta\theta$'); ax.set_ylabel(r'$c_S(\Delta\theta)$'); ax.set_title('Partner-mode entropy coefficient'); save('fig_entropy.pdf')
# Pauli blocking packet plot
ws=np.linspace(.15,3,120); fig,ax=plt.subplots(figsize=(5.8,3.3))
for d0 in [np.pi/2,2.5,np.pi*.95]:
 vals=[]
 for w in ws:
  sig=1/(2*w); kval=np.linspace(-8*sig,8*sig,6000); dens=np.exp(-kval**2/(2*sig**2))/(np.sqrt(2*np.pi)*sig); meanp=np.trapezoid(dens*np.sin(d0/2)**2/np.cosh(np.pi*kval)**2,kval); vals.append(1-2*meanp)
 ax.plot(ws,vals,label=fr'$\Delta\theta={d0:.2f}$')
ax.axhline(0,ls='--',lw=.8); ax.set_xlabel(r'log-frequency packet width $w$'); ax.set_ylabel(r'$\Delta N_q$'); ax.legend(frameon=False); ax.set_title('Packet-resolved Pauli blocking (scale-invariant prediction)'); save('fig_block.pdf')
print('generated', [x for x in os.listdir(out) if x.endswith('.pdf')])
# Charge comparison determinant: explicitly comparison-kernel branch only
xis=np.linspace(-np.pi,np.pi,500); fig,ax=plt.subplots(figsize=(5.8,3.3))
for d0 in [np.pi/4,np.pi/2,3*np.pi/4,np.pi]:
    y=np.sin(d0/2)*np.sin(xis/2)
    # Plot only the domain y^2 <= 1/2 established by the stated comparison theorem.
    mask=y**2 <= 0.5 + 1e-12
    arg=np.abs(y[mask])
    vartheta=4*np.arcsin(np.clip(arg,0,1))
    exponent=-0.5*(vartheta/(2*np.pi))**2
    ax.plot(xis[mask],exponent,label=fr'$\Delta\theta={d0:.2f}$')
ax.set_xlabel(r'counting field $\xi$'); ax.set_ylabel(r'$L^{-1}\log\mathcal{D}_\xi$')
ax.legend(frameon=False); ax.set_title('Frequency-window comparison determinant (not contact FCS)'); save('fig_chargefcs.pdf')
